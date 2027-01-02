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

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.PriorityBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.sampler.GrammarSession;
import cab.ml.juno.sampler.MinTokenFloor;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatTemplateFormatter;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Iteration-level running set: overlapping decode and chunked prefill share
 * engine steps. Fairness prefers decode when the step slot budget is full.
 * Stream and non-stream members are first-class.
 */
final class ContinuousBatchEngine {

	private static final Logger log = Logger.getLogger(ContinuousBatchEngine.class.getName());
	/** When {@code false}, admit runs full prefill (pre-mix baseline for bake-off). Default {@code true}. */
	static final String MIXED_PREFILL_PROPERTY = "juno.continuous.mixedPrefill";

	private final GenerationLoop loop;
	private final int maxRunning;
	private final long admitWindowMs;
	private final boolean mixedPrefill;
	private final PriorityBlockingQueue<Pending> waiting = new PriorityBlockingQueue<>();
	private final List<Slot> running = new ArrayList<>();

	private volatile boolean active = true;
	private int admittedSinceLastStep;

	ContinuousBatchEngine(GenerationLoop loop, int maxRunning, long admitWindowMs) {
		if (loop == null)
			throw new IllegalArgumentException("loop must not be null");
		if (maxRunning < 1)
			throw new IllegalArgumentException("maxRunning must be >= 1");
		if (admitWindowMs < 0)
			throw new IllegalArgumentException("admitWindowMs must be >= 0");
		this.loop = loop;
		this.maxRunning = maxRunning;
		this.admitWindowMs = admitWindowMs;
		this.mixedPrefill = mixedPrefillEnabled();
		if (!mixedPrefill)
			log.info("continuous mixed prefill disabled — admit-time full prefill (bake-off baseline)");
	}

	static boolean mixedPrefillEnabled() {
		String raw = System.getProperty(MIXED_PREFILL_PROPERTY, "true");
		return !"false".equalsIgnoreCase(raw.strip()) && !"0".equals(raw.strip());
	}

	void start() {
		Thread.ofVirtual().name("continuous-engine").start(this::runLoop);
	}

	void shutdown() {
		active = false;
	}

	void submit(InferenceRequest request, TokenConsumer consumer, CompletableFuture<GenerationResult> future) {
		waiting.offer(new Pending(request, consumer, future));
	}

	private void runLoop() {
		while (active) {
			try {
				if (running.isEmpty()) {
					long wait = Math.max(admitWindowMs, 50L);
					Pending first = waiting.poll(wait, TimeUnit.MILLISECONDS);
					if (first == null)
						continue;
					admit(first);
				}
				drainAdmit();
				if (running.isEmpty())
					continue;
				engineStep();
				coalesceAdmit();
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				break;
			} catch (Throwable t) {
				// Throwable, not Exception: an Error escaping here would end this thread, and
				// every running and later request would wait forever. Fail the running ones and
				// keep serving; an out-of-heap error frees its memory as the step unwinds.
				log.warning("Continuous engine error: " + t);
				failAllRunning(t);
			}
		}
		log.fine("Continuous engine loop stopped");
	}

	private void drainAdmit() {
		while (running.size() < maxRunning) {
			Pending p = waiting.poll();
			if (p == null)
				break;
			admit(p);
		}
	}

	private void coalesceAdmit() throws InterruptedException {
		if (running.size() >= maxRunning || admitWindowMs <= 0)
			return;
		Pending p = waiting.poll(admitWindowMs, TimeUnit.MILLISECONDS);
		if (p != null) {
			admit(p);
			drainAdmit();
		}
	}

	private void admit(Pending pending) {
		if (pending.consumer().cancelled()) {
			pending.future().complete(cancelledBeforeDecode(pending.request().kvCacheKey(), 0, Instant.now()));
			return;
		}
		try {
			Slot slot = createSlot(pending);
			running.add(slot);
			admittedSinceLastStep++;
		} catch (Throwable t) {
			log.warning("Admit failed for " + pending.request().requestId() + ": " + t);
			loop.releaseAfterFailure(pending.request(), t);
			pending.future().completeExceptionally(t);
		}
	}

	/**
	 * Admit without blocking on full prefill when mixed mode is on — remaining
	 * prompt work runs as ubatch chunks mixed into later engine steps. When
	 * {@link #MIXED_PREFILL_PROPERTY} is {@code false}, runs admit-time full
	 * prefill (bake-off baseline).
	 */
	private Slot createSlot(Pending pending) {
		InferenceRequest request = pending.request();
		Tokenizer tokenizer = loop.tokenizer();
		KVCacheManager kvCache = loop.kvCache();
		InferencePipeline pipeline = loop.pipeline();

		ChatTemplateFormatter formatter = ChatTemplateFormatter.forModelType(request.modelId());
		String prompt = formatter.format(request.messages());
		int[] promptIds = PromptEncoder.encode(tokenizer, prompt, request.requestId());
		promptIds = ReasoningChannel.openForGrammar(tokenizer, promptIds, request.samplingParams().grammar() != null);
		ContextWindow window = ContextWindow.open(request, promptIds, tokenizer, pipeline, null);
		promptIds = window.fitPrompt(promptIds);

		final String kvKey = request.kvCacheKey();
		final boolean hasSession = request.sessionId() != null;
		boolean loraPlay = cab.ml.juno.node.LoraMmqPolicy.isPlaybackContext();

		int startPos = 0;
		// As in GenerationLoop: a session whose adapters (x_juno_loras) changed starts from an empty KV.
		cab.ml.juno.lora.LoraSelection previousLoras = cab.ml.juno.node.LoraRequestSelections.shared().set(kvKey,
				request.loras());
		if (hasSession && (window.movedKv() || !previousLoras.key().equals(request.loras().key())))
			dropSessionKv(kvCache, pipeline, kvKey);
		// Only this request's own entry: another session's positions are not under kvKey.
		var prefixMatch = kvCache.findLongestPrefix(promptIds, kvKey);
		if (hasSession && !loraPlay && !window.movedKv() && prefixMatch.isHit()) {
			startPos = prefixMatch.matchedTokens();
			log.info("Prefix cache hit: " + startPos + "/" + promptIds.length + " tokens cached (session=" + kvKey
					+ ")");
		}
		SharedPrefixPool shared = loop.sharedPrefixes();
		if (startPos == 0 && shared != null) {
			// The session's own entry, if any, no longer describes its KV once shared rows replace it.
			if (hasSession)
				kvCache.invalidatePrefix(kvKey);
			startPos = shared.shareInto(kvKey, promptIds);
			if (startPos > 0)
				log.info("Shared prefix: " + startPos + "/" + promptIds.length + " tokens from an earlier prompt (kvKey="
						+ kvKey + ")");
		}

		pending.consumer().onPrefillStart(promptIds.length);
		ContinuousPrefillState prefill;
		if (!mixedPrefill) {
			int prefillSteps = promptIds.length - 1 - startPos;
			if (prefillSteps > 0) {
				PrefillChunker.run(pipeline, loop.prefillMode(), loop.prefillBatchSize(), kvKey, promptIds, startPos);
			}
			pending.consumer().onPrefillComplete();
			prefill = ContinuousPrefillState.start(promptIds, promptIds.length > 0 ? promptIds.length - 1 : 0);
		} else {
			prefill = ContinuousPrefillState.start(promptIds, startPos);
		}

		int decodeBase = promptIds.length > 0 ? promptIds.length - 1 : 0;
		SamplingParams params = loop.resolveSamplingParams(request.samplingParams());
		Slot slot = new Slot(request, pending.consumer(), pending.future(), Instant.now(), kvKey, hasSession,
				promptIds.clone(), promptIds.length, decodeBase, prefill, params,
				GrammarBinding.open(tokenizer, params, kvKey),
				loop.minTokenFloor(request.samplingParams()));
		slot.reasoning = ReasoningChannel.of(tokenizer, promptIds);
		slot.stream = tokenizer.openStreamContext();
		slot.window = window;
		if (prefill.isComplete()) {
			slot.phase = Phase.DECODE;
			if (mixedPrefill)
				pending.consumer().onPrefillComplete();
		}
		return slot;
	}

	private static GenerationResult cancelledBeforeDecode(String kvKey, int promptTokens, Instant start) {
		return new GenerationResult(kvKey, "", List.of(), promptTokens, 0, GenerationResult.StopReason.CANCELLED,
				Instant.now(), Duration.between(start, Instant.now()));
	}

	/**
	 * Ends the cancelled requests whose prompt is still being prefilled. Their KV holds only part of the prompt, so it
	 * is dropped and never kept for a later turn or another request.
	 */
	private void retireCancelledPrefills() {
		for (Slot s : List.copyOf(running)) {
			if (s.isDecode() || !s.consumer.cancelled())
				continue;
			running.remove(s);
			dropSessionKv(loop.kvCache(), loop.pipeline(), s.kvKey);
			if (!s.hasSession)
				cab.ml.juno.node.LoraRequestSelections.shared().clear(s.kvKey);
			s.future.complete(cancelledBeforeDecode(s.kvKey, s.promptLen, s.start));
		}
	}

	private void engineStep() {
		retireCancelledPrefills();
		ContinuousMixedStepPolicy.Plan<Slot> plan = ContinuousMixedStepPolicy.plan(running, maxRunning,
				loop.prefillBatchSize(), Slot::isDecode, s -> s.prefill.remainingTokens());

		int admitted = admittedSinceLastStep;
		admittedSinceLastStep = 0;

		int prefillChunks = runPrefillChunks(plan.prefill());
		List<Slot> justFinished = runDecode(plan.decode());
		retireFinished(justFinished);

		ContinuousStepEvent ev = new ContinuousStepEvent();
		ev.runningSetSize = running.size() + justFinished.size();
		ev.decodeBatchSize = plan.decode().size();
		ev.prefillChunks = prefillChunks;
		ev.prefillTokens = plan.prefill().stream().mapToInt(ContinuousMixedStepPolicy.PrefillWork::tokenBudget).sum();
		ev.admitted = admitted;
		ev.retired = justFinished.size();
		ev.commit();
	}

	private int runPrefillChunks(List<ContinuousMixedStepPolicy.PrefillWork<Slot>> works) {
		if (works.isEmpty())
			return 0;
		InferencePipeline pipeline = loop.pipeline();
		PrefillMode mode = loop.prefillMode();
		int done = 0;
		for (ContinuousMixedStepPolicy.PrefillWork<Slot> work : works) {
			Slot s = work.member();
			ContinuousPrefillState.Chunk chunk = s.prefill.nextChunk(work.tokenBudget());
			if (chunk.isEmpty())
				continue;
			runOneChunk(pipeline, mode, s, chunk);
			s.prefill.advance(chunk.tokenCount());
			done++;
			if (s.prefill.isComplete()) {
				s.phase = Phase.DECODE;
				s.consumer.onPrefillComplete();
			}
		}
		return done;
	}

	private static void runOneChunk(InferencePipeline pipeline, PrefillMode mode, Slot slot,
			ContinuousPrefillState.Chunk chunk) {
		if (mode == PrefillMode.SINGLE) {
			for (int i = 0; i < chunk.tokenCount(); i++) {
				int pos = chunk.startPos() + i;
				int[] slice = Arrays.copyOfRange(slot.allTokens, 0, pos + 1);
				pipeline.forward(slot.kvKey, slice, pos);
			}
			return;
		}
		pipeline.prefillBatch(slot.kvKey, chunk.tokens(), chunk.startPos());
	}

	private List<Slot> runDecode(List<Slot> batch) {
		if (batch.isEmpty())
			return List.of();

		List<Slot> active = new ArrayList<>(batch.size());
		List<String> ids = new ArrayList<>(batch.size());
		List<int[]> toks = new ArrayList<>(batch.size());
		List<Integer> pos = new ArrayList<>(batch.size());
		for (Slot s : batch) {
			// Defense-in-depth: a slot reaching maxTokens is retired from `running` (see
			// retireFinished) in the same engineStep() that finishes it, so plan.decode() —
			// derived from `running` — should never hand this method an already-finished slot
			// on a later call. Kept as a guard rather than an assertion in case a future
			// scheduling change (ContinuousMixedStepPolicy) stops guaranteeing that invariant.
			if (s.generated.size() >= s.params.maxTokens())
				continue;
			active.add(s);
			ids.add(s.kvKey);
			toks.add(s.allTokens);
			pos.add(s.window.place(loop.pipeline(), s.kvKey, s.decodeBase + s.generated.size(), 1));
		}
		if (active.isEmpty())
			return List.of();

		float[][] logitsBatch = loop.pipeline().forwardBatch(ids, toks, pos);
		Sampler sampler = loop.sampler();
		Tokenizer tokenizer = loop.tokenizer();

		List<Slot> justFinished = new ArrayList<>();
		for (int j = 0; j < active.size(); j++) {
			Slot s = active.get(j);
			float[] logits = logitsBatch[j];
			int[] historyArr = s.historyBuf.toTrimmedArray();
			int nextToken = sampler.sample(logits, s.params, historyArr, s.rng, s.reasoning.gate(s.grammar), s.floor);

			if (nextToken == tokenizer.eosTokenId()) {
				s.eosFilter.discardHeld();
				s.stopFilter.discardHeld();
				s.reason = GenerationResult.StopReason.EOS_TOKEN;
				justFinished.add(s);
			} else if (sampler.isStopToken(nextToken, s.params)) {
				s.eosFilter.discardHeld();
				s.stopFilter.discardHeld();
				s.reason = GenerationResult.StopReason.STOP_TOKEN;
				justFinished.add(s);
			} else {
				String piece = s.stream.append(nextToken);
				// reasoning, or one of its tags: never seen by the answer's filters
				boolean reasoned = s.reasoning.route(nextToken, piece, s.generated.size(), s.consumer);
				EosOutputFilter.Outcome eosOut = reasoned ? EosOutputFilter.Outcome.PASS
						: s.eosFilter.accept(piece, !s.floor.holdsOpen(s.generated.size()));
				StopSequenceFilter.Outcome stopOut = reasoned ? StopSequenceFilter.Outcome.PASS
						: s.stopFilter.accept(eosOut.emit());
				if (!stopOut.emit().isEmpty()) {
					s.consumer.onToken(stopOut.emit(), nextToken, s.generated.size());
					TokenProducedEvent tpe = new TokenProducedEvent();
					tpe.requestId = s.kvKey;
					tpe.position = s.generated.size();
					tpe.commit();
				}
				if (eosOut.stop()) {
					s.reason = GenerationResult.StopReason.EOS_TOKEN;
					justFinished.add(s);
				} else if (stopOut.stop()) {
					s.reason = GenerationResult.StopReason.STOP_TOKEN;
					justFinished.add(s);
				} else {
					s.generated.add(nextToken);
					s.historyBuf.append(nextToken);
					s.allTokens = GenerationLoop.appendToken(s.allTokens, nextToken);
					if (s.generated.size() >= s.params.maxTokens()) {
						s.reason = GenerationResult.StopReason.MAX_TOKENS;
						justFinished.add(s);
					} else if (s.consumer.cancelled()) {
						s.reason = GenerationResult.StopReason.CANCELLED;
						justFinished.add(s);
					}
				}
			}
		}
		return justFinished;
	}

	private void retireFinished(List<Slot> finished) {
		if (finished.isEmpty())
			return;
		KVCacheManager kvCache = loop.kvCache();
		InferencePipeline pipeline = loop.pipeline();
		for (Slot s : finished) {
			running.remove(s);
			completeSlot(s, kvCache, pipeline);
		}
	}

	private void completeSlot(Slot s, KVCacheManager kvCache, InferencePipeline pipeline) {
		try {
			s.reason = GenerationLoop.flushHeldText(s.reason, s.stream, s.eosFilter, s.stopFilter, s.consumer,
					s.generated.size());

			if (s.hasSession && s.window.movedKv()) {
				// Shifted or cut: this KV no longer lines up with the prompt, so it cannot
				// serve the session's next turn as a prefix.
				dropSessionKv(kvCache, pipeline, s.kvKey);
			} else if (s.hasSession) {
				int[] prompt = java.util.Arrays.copyOf(s.allTokens, s.promptLen);
				kvCache.cachePrefix(prompt, s.promptLen, s.kvKey);
				if (loop.sharedPrefixes() != null)
					loop.sharedPrefixes().retain(s.kvKey, prompt);
			} else {
				// No cachePrefix call: the KV released here is the only KV this slot owned, so
				// a trie entry registered for it would dangle immediately and a later session
				// request with the same prompt would match it and skip prefill. The shared pool
				// keeps its own copy of the prompt first.
				if (loop.sharedPrefixes() != null && !s.window.movedKv())
					loop.sharedPrefixes().retain(s.kvKey, java.util.Arrays.copyOf(s.allTokens, s.promptLen));
				kvCache.evict(s.kvKey);
				pipeline.evict(s.kvKey);
				cab.ml.juno.node.LoraRequestSelections.shared().clear(s.kvKey);
			}

			s.future.complete(new GenerationResult(s.kvKey, s.stopFilter.text(), s.generated, s.promptLen,
					s.generated.size(), s.reason, Instant.now(), Duration.between(s.start, Instant.now()),
					s.reasoning.reasoning()));
		} catch (Throwable t) {
			loop.releaseAfterFailure(s.request, t);
			s.future.completeExceptionally(t);
		}
	}

	private static void dropSessionKv(KVCacheManager kvCache, InferencePipeline pipeline, String kvKey) {
		kvCache.evict(kvKey);
		kvCache.invalidatePrefix(kvKey);
		pipeline.evict(kvKey);
	}

	private void failAllRunning(Throwable t) {
		List<Slot> copy = new ArrayList<>(running);
		running.clear();
		for (Slot s : copy) {
			loop.releaseAfterFailure(s.request, t);
			s.future.completeExceptionally(t);
		}
	}

	private record Pending(InferenceRequest request, TokenConsumer consumer,
			CompletableFuture<GenerationResult> future) implements Comparable<Pending> {
		@Override
		public int compareTo(Pending other) {
			return request.compareTo(other.request);
		}
	}

	private enum Phase {
		PREFILL, DECODE
	}

	private static final class Slot {
		final InferenceRequest request;
		final TokenConsumer consumer;
		final CompletableFuture<GenerationResult> future;
		final Instant start;
		final String kvKey;
		final boolean hasSession;
		int[] allTokens;
		final int promptLen;
		final int decodeBase;
		final ContinuousPrefillState prefill;
		final SamplingParams params;
		final Random rng;
		final GrammarSession grammar;
		/** Keeps the reply's reasoning apart from its answer; set once the prompt is encoded. */
		ReasoningChannel reasoning = ReasoningChannel.NONE;
		// Per slot: a minimum on one request must not hold another slot in the same
		// running set open.
		final MinTokenFloor floor;
		final List<Integer> generated = new ArrayList<>();
		final GrowableIntArray historyBuf = new GrowableIntArray();
		final EosOutputFilter eosFilter = new EosOutputFilter();
		final StopSequenceFilter stopFilter;
		Tokenizer.StreamContext stream;
		GenerationResult.StopReason reason = GenerationResult.StopReason.MAX_TOKENS;
		Phase phase;
		ContextWindow window;

		Slot(InferenceRequest request, TokenConsumer consumer, CompletableFuture<GenerationResult> future,
				Instant start, String kvKey, boolean hasSession, int[] allTokens, int promptLen, int decodeBase,
				ContinuousPrefillState prefill, SamplingParams params, GrammarSession grammar, MinTokenFloor floor) {
			this.request = request;
			this.consumer = consumer;
			this.future = future;
			this.start = start;
			this.kvKey = kvKey;
			this.hasSession = hasSession;
			this.allTokens = allTokens;
			this.promptLen = promptLen;
			this.decodeBase = decodeBase;
			this.prefill = prefill;
			this.params = params;
			this.rng = params.seed() != null ? new Random(params.seed()) : null;
			this.grammar = grammar;
			this.floor = floor;
			this.stopFilter = new StopSequenceFilter(params.stopStrings());
			this.phase = prefill.isComplete() ? Phase.DECODE : Phase.PREFILL;
		}

		boolean isDecode() {
			return phase == Phase.DECODE;
		}
	}
}
