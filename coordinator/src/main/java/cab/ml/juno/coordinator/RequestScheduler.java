/*
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package cab.ml.juno.coordinator;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.PriorityBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KvPageCounts;
import cab.ml.juno.kvcache.ServeScheduleOptions;

/**
 * Priority-aware request scheduler with optional micro-batching.
 *
 * ── Batching disabled (BatchConfig.disabled() or 2-arg constructor) ──────────
 * Original behaviour: every request dispatched immediately on its own virtual
 * thread. submit() returns a future that completes when generation finishes.
 *
 * ── Batching enabled (BatchConfig with maxBatchSize > 1) ─────────────────────
 * A single background virtual thread runs the batch-collect loop:
 *
 * loop: 1. Block on queue.poll(batchWindowMs) — wait for first request 2. Keep
 * collecting until batchWindowMs has passed since the first request or
 * maxBatchSize requests have arrived, whichever comes first 3. Dispatch the batch
 * on a new virtual thread via generateBatch() 4. Each result completes the
 * corresponding CompletableFuture 5. Immediately resume collecting the next
 * batch
 *
 * The batch dispatch thread runs concurrently with collection, so the collector
 * never blocks waiting for GPU work to finish.
 *
 * ── Streaming
 * ───────────────────────────────────────────────────────────────── Both paths
 * deliver tokens via TokenConsumer. Batching is transparent.
 *
 * ── Thread safety
 * ─────────────────────────────────────────────────────────────
 * PriorityBlockingQueue: producer/consumer coordination ConcurrentHashMap:
 * request-id → inflight entry mapping volatile running: clean shutdown signal
 */
public final class RequestScheduler {

	private static final Logger log = Logger.getLogger(RequestScheduler.class.getName());

	private final int maxQueueDepth;
	private final PriorityBlockingQueue<InferenceRequest> queue;
	private final GenerationLoop generationLoop;
	private final BatchConfig batchConfig;
	private final ServeScheduleOptions schedule;
	private final ContinuousBatchEngine continuousEngine;
	private final ConcurrentHashMap<String, InflightEntry> inflight = new ConcurrentHashMap<>();
	/** Sessions a save, restore or delete holds ({@link #withSessionHeld}); guarded with admission by {@link #sessionGate}. */
	private final java.util.Set<String> heldSessions = ConcurrentHashMap.newKeySet();
	private final Object sessionGate = new Object();

	private volatile boolean running = true;

	// ── Constructors ──────────────────────────────────────────────────────────

	/**
	 * Backward-compatible 2-arg constructor — batching disabled. All existing tests
	 * and callers compile and pass without change.
	 */
	public RequestScheduler(int maxQueueDepth, GenerationLoop generationLoop) {
		this(maxQueueDepth, generationLoop, BatchConfig.disabled());
	}

	/**
	 * Full constructor with explicit batching config. Starts the background collect
	 * loop when batching is enabled.
	 */
	public RequestScheduler(int maxQueueDepth, GenerationLoop generationLoop, BatchConfig batchConfig) {
		this(maxQueueDepth, generationLoop, batchConfig, ServeScheduleOptions.defaults());
	}

	/**
	 * Full constructor. {@code continuous} schedule starts the running-set engine
	 * (streams included). {@code static} keeps the static micro-batch collector
	 * (SSE isolated).
	 */
	public RequestScheduler(int maxQueueDepth, GenerationLoop generationLoop, BatchConfig batchConfig,
			ServeScheduleOptions schedule) {
		if (maxQueueDepth < 1)
			throw new IllegalArgumentException("maxQueueDepth must be >= 1");
		if (generationLoop == null)
			throw new IllegalArgumentException("generationLoop must not be null");
		if (batchConfig == null)
			throw new IllegalArgumentException("batchConfig must not be null");
		if (schedule == null)
			throw new IllegalArgumentException("schedule must not be null");

		this.maxQueueDepth = maxQueueDepth;
		this.generationLoop = generationLoop;
		this.batchConfig = batchConfig;
		this.schedule = schedule;
		this.queue = new PriorityBlockingQueue<>(maxQueueDepth);

		if (schedule.mode() == ServeScheduleOptions.Mode.CONTINUOUS) {
			BatchConfig running = ServeSchedulePolicy.runningSetConfig(batchConfig);
			this.continuousEngine = new ContinuousBatchEngine(generationLoop, running.maxBatchSize(),
					running.batchWindowMs());
			this.continuousEngine.start();
		} else {
			this.continuousEngine = null;
			if (batchConfig.isBatchingEnabled())
				startBatchDispatchLoop();
		}
	}

	// ── Public API ────────────────────────────────────────────────────────────

	/**
	 * Submit a request for async execution. Returns immediately. Tokens delivered
	 * via consumer; future completes on generation finish. Cancelling the future, or a consumer that reports
	 * {@link TokenConsumer#cancelled()}, ends the generation at its next token.
	 *
	 * @throws QueueFullException if queue has reached maxQueueDepth
	 */
	public CompletableFuture<GenerationResult> submit(InferenceRequest request, TokenConsumer tokenConsumer) {
		if (inflight.size() >= maxQueueDepth) {
			throw new QueueFullException("Request queue full (" + maxQueueDepth + "). Retry later.",
					estimateRetryAfterSeconds());
		}

		CompletableFuture<GenerationResult> future = new CompletableFuture<>();
		TokenConsumer consumer = new CancellableConsumer(tokenConsumer, future);
		// Register to inflight BEFORE queue.offer() — no lost-wakeup risk
		InflightEntry entry = new InflightEntry(request, consumer, future);
		if (request.sessionId() != null) {
			synchronized (sessionGate) {
				if (heldSessions.contains(request.sessionId()))
					throw new SessionBusyException("session " + request.sessionId()
							+ " is being saved, restored or deleted; retry when that call returns");
				inflight.put(request.requestId(), entry);
			}
		} else {
			inflight.put(request.requestId(), entry);
		}

		if (continuousEngine != null) {
			continuousEngine.submit(request, consumer, future);
			future.whenComplete((r, e) -> inflight.remove(request.requestId()));
			return future;
		}

		if (!batchConfig.isBatchingEnabled() || !consumer.batchEligible()) {
			dispatchSingle(request, consumer, future);
		} else {
			queue.offer(request);
		}
		// Batching enabled and batch-eligible: background loop picks it up from the queue

		return future;
	}

	/**
	 * Submit and block until generation completes (non-streaming use case).
	 *
	 * @throws QueueFullException if queue has reached maxQueueDepth
	 */
	public GenerationResult submitAndWait(InferenceRequest request) {
		return submit(request, TokenConsumer.discard()).join();
	}

	/**
	 * Refuses, before anything is queued, a request that asks for context shifting
	 * where it cannot work; see {@link GenerationLoop#requireContextShiftSupported}.
	 *
	 * @throws IllegalArgumentException naming why
	 */
	public void requireContextShiftSupported(InferenceRequest request) {
		generationLoop.requireContextShiftSupported(request);
	}

	/** Work done while a session is held ({@link #withSessionHeld}). */
	@FunctionalInterface
	public interface SessionCall<T> {
		T run() throws java.io.IOException;
	}

	/**
	 * Runs {@code call} with {@code sessionId} held: no request of the session is in flight when it starts (each
	 * request leaves the in-flight set only after its turn's KV is settled), and none is admitted until it returns,
	 * so the session's KV does not change underneath it.
	 *
	 * @throws SessionBusyException if a request of the session is in flight or another call holds it
	 */
	public <T> T withSessionHeld(String sessionId, SessionCall<T> call) throws java.io.IOException {
		synchronized (sessionGate) {
			if (heldSessions.contains(sessionId))
				throw new SessionBusyException("session " + sessionId + " is held by another save, restore or delete");
			for (InflightEntry e : inflight.values())
				if (sessionId.equals(e.request().sessionId()))
					throw new SessionBusyException("session " + sessionId
							+ " has a request in flight; retry once its reply has finished");
			heldSessions.add(sessionId);
		}
		try {
			return call.run();
		} finally {
			heldSessions.remove(sessionId);
		}
	}

	/** Stop the batch dispatch loop / continuous engine. No-op if neither was started. */
	public void shutdown() {
		running = false;
		if (continuousEngine != null)
			continuousEngine.shutdown();
	}

	public ServeScheduleOptions schedule() {
		return schedule;
	}

	/**
	 * The generation loop this scheduler dispatches onto — its
	 * {@link GenerationLoop#tokenizer()} and {@link GenerationLoop#pipeline()}
	 * are what {@link EmbeddingsHandler} needs to extract embeddings directly,
	 * bypassing the sampler-driven token generation path entirely.
	 */
	GenerationLoop generationLoop() {
		return generationLoop;
	}

	/** Cumulative prefix-trie lookups since process start. */
	public long prefixLookups() {
		return generationLoop.kvCache().prefixLookups();
	}

	/** Cumulative prefix-trie hits since process start. */
	public long prefixHits() {
		return generationLoop.kvCache().prefixHits();
	}

	/** Requests started from a finished request's kept prompt since startup; 0 when sharing is off. */
	public long sharedPrefixHits() {
		SharedPrefixPool p = generationLoop.sharedPrefixes();
		return p == null ? 0 : p.hits();
	}

	/** Prompt positions those requests did not compute. */
	public long sharedPrefixTokens() {
		SharedPrefixPool p = generationLoop.sharedPrefixes();
		return p == null ? 0 : p.sharedTokens();
	}

	/** Prompt positions kept for sharing now. */
	public long sharedPrefixHeldTokens() {
		SharedPrefixPool p = generationLoop.sharedPrefixes();
		return p == null ? 0 : p.heldTokens();
	}

	/** The most prompt positions kept for sharing; 0 when sharing is off. */
	public int sharedPrefixBudget() {
		SharedPrefixPool p = generationLoop.sharedPrefixes();
		return p == null ? 0 : p.budgetTokens();
	}

	/**
	 * The paged KV's pages now (live, idle) and those whose storage was released since startup; all zero on the
	 * static schedule's dense KV and on remote stages.
	 */
	public KvPageCounts kvPages() {
		return KvPageCounts.sum(generationLoop.pipeline().pagedKvArenas());
	}

	/** {@code prefixHits / prefixLookups}, or {@code 0} when no lookups. */
	public double prefixHitRate() {
		return generationLoop.kvCache().prefixHitRate();
	}

	public int queueDepth() {
		return queue.size();
	}

	public int maxQueueDepth() {
		return maxQueueDepth;
	}

	// ── Batch dispatch loop ───────────────────────────────────────────────────

	private void startBatchDispatchLoop() {
		Thread.ofVirtual().name("batch-collector").start(() -> {
			while (running) {
				try {
					List<InferenceRequest> batch = collectBatch();
					if (batch.isEmpty())
						continue;
					dispatchBatch(batch);
				} catch (InterruptedException e) {
					Thread.currentThread().interrupt();
					break;
				} catch (Throwable t) {
					// Throwable: an Error escaping would stop collection, and every later request would wait.
					log.warning("Batch dispatch error: " + t);
				}
			}
			log.fine("Batch dispatch loop stopped");
		});
	}

	/**
	 * Collect up to maxBatchSize requests. Blocks up to batchWindowMs for the
	 * first, then holds the batch open until batchWindowMs has passed since the
	 * first arrived or the batch is full, whichever comes first.
	 */
	private List<InferenceRequest> collectBatch() throws InterruptedException {
		List<InferenceRequest> batch = new ArrayList<>(batchConfig.maxBatchSize());

		long windowMs = batchConfig.batchWindowMs();
		InferenceRequest first = (windowMs > 0) ? queue.poll(windowMs, TimeUnit.MILLISECONDS) : queue.poll();

		if (first == null)
			return batch;
		batch.add(first);

		long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(windowMs);
		while (batch.size() < batchConfig.maxBatchSize()) {
			long remaining = deadline - System.nanoTime();
			InferenceRequest next = remaining > 0 ? queue.poll(remaining, TimeUnit.NANOSECONDS) : queue.poll();
			if (next == null)
				break;
			batch.add(next);
		}

		return batch;
	}

	/**
	 * Dispatch a collected batch on a new virtual thread so the collector loop can
	 * resume immediately.
	 */
	private void dispatchBatch(List<InferenceRequest> requests) {
		Thread.ofVirtual().name("batch-gen-" + requests.get(0).requestId()).start(() -> {
			List<BatchEntry> entries = new ArrayList<>(requests.size());
			for (InferenceRequest req : requests) {
				InflightEntry e = inflight.get(req.requestId());
				if (e != null)
					entries.add(new BatchEntry(e.request(), e.consumer()));
			}
			if (entries.isEmpty())
				return;

			try {
				List<GenerationResult> results = generationLoop.generateBatch(entries);
				for (int i = 0; i < entries.size(); i++) {
					String id = entries.get(i).request().requestId();
					InflightEntry inflt = inflight.remove(id);
					if (inflt != null)
						inflt.future().complete(results.get(i));
				}
			} catch (Throwable t) {
				// Throwable, not Exception: an Error (out of Java heap, say) must end the
				// requests too, or their futures are never completed and the clients wait.
				log.warning("Batch generation failed: " + t);
				for (BatchEntry entry : entries) {
					InflightEntry inflt = inflight.remove(entry.request().requestId());
					if (inflt != null)
						inflt.future().completeExceptionally(t);
				}
			}
		});
	}

	// ── Single-request dispatch (batching disabled) ───────────────────────────

	private void dispatchSingle(InferenceRequest request, TokenConsumer consumer,
			CompletableFuture<GenerationResult> future) {
		Thread.ofVirtual().name("gen-" + request.requestId()).start(() -> {
			try {
				GenerationResult result = generationLoop.generate(request, consumer);
				future.complete(result);
			} catch (Throwable t) {
				// Throwable, not Exception: an Error must end the request too (see the batch path).
				log.warning("Generation failed for " + request.requestId() + ": " + t);
				future.completeExceptionally(t);
			} finally {
				queue.remove(request);
				inflight.remove(request.requestId());
			}
		});
	}

	private int estimateRetryAfterSeconds() {
		return Math.max(1, inflight.size() * 2);
	}

	// ── Inner types ───────────────────────────────────────────────────────────

	private record InflightEntry(InferenceRequest request, TokenConsumer consumer,
			CompletableFuture<GenerationResult> future) {
	}

	public static final class QueueFullException extends RuntimeException {
		private static final long serialVersionUID = QueueFullException.class.getName().hashCode();
		private final int retryAfterSeconds;

		public QueueFullException(String message, int retryAfterSeconds) {
			super(message);
			this.retryAfterSeconds = retryAfterSeconds;
		}

		public int retryAfterSeconds() {
			return retryAfterSeconds;
		}
	}
}