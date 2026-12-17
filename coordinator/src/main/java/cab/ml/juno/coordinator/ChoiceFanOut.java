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
import java.util.UUID;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.IntFunction;

/**
 * Several independent choices for one prompt ({@code n}), built above the
 * scheduler.
 *
 * <p>Choice {@code i} is the request itself with its own request id and, when
 * the request is seeded with {@code s}, seed {@code s + i}; an unseeded request
 * gives unseeded choices. Each choice is an ordinary request, so the static
 * schedule batches the choices through {@code --parallel}, the continuous
 * schedule runs them in its running set, and a cluster sees single requests:
 * no scheduler, KV or node change. Choice {@code i} therefore produces exactly
 * what a single request with seed {@code s + i} produces.
 */
public final class ChoiceFanOut {

	/** How a choice is handed to the scheduler. */
	@FunctionalInterface
	public interface Submitter {
		CompletableFuture<GenerationResult> submit(InferenceRequest request, TokenConsumer consumer);
	}

	private ChoiceFanOut() {
	}

	/**
	 * @param n number of choices, at least 1; {@code n == 1} returns the request
	 *          itself
	 * @throws IllegalArgumentException when {@code n < 1} or the request holds a
	 *                                  session (one KV history cannot carry
	 *                                  several answers)
	 */
	public static List<InferenceRequest> requests(InferenceRequest base, int n) {
		if (n < 1)
			throw new IllegalArgumentException("n must be >= 1, got: " + n);
		if (n == 1)
			return List.of(base);
		if (base.sessionId() != null)
			throw new IllegalArgumentException("several choices cannot share a session");
		Long seed = base.samplingParams().seed();
		List<InferenceRequest> out = new ArrayList<>(n);
		for (int i = 0; i < n; i++) {
			var params = seed == null ? base.samplingParams() : base.samplingParams().withSeed(seed + i);
			out.add(new InferenceRequest(i == 0 ? base.requestId() : UUID.randomUUID().toString(), null,
					base.modelId(), base.messages(), params, base.priority(), base.receivedAt(),
					base.contextShift(), base.loras()));
		}
		return out;
	}

	/**
	 * Submits every choice. If one is refused (queue full), the choices already
	 * submitted are cancelled and the refusal is rethrown.
	 */
	public static List<CompletableFuture<GenerationResult>> submitAll(Submitter submitter,
			List<InferenceRequest> requests, IntFunction<TokenConsumer> consumerFor) {
		List<CompletableFuture<GenerationResult>> futures = new ArrayList<>(requests.size());
		try {
			for (int i = 0; i < requests.size(); i++)
				futures.add(submitter.submit(requests.get(i), consumerFor.apply(i)));
		} catch (RuntimeException e) {
			cancelAll(futures);
			throw e;
		}
		return futures;
	}

	/**
	 * Waits for every choice and returns the results in index order. The first
	 * failure cancels the choices still running and is rethrown as it was
	 * raised (unwrapped from {@link CompletionException}).
	 */
	public static List<GenerationResult> gather(List<CompletableFuture<GenerationResult>> futures) {
		AtomicReference<Throwable> first = new AtomicReference<>();
		for (CompletableFuture<GenerationResult> f : futures) {
			f.whenComplete((r, e) -> {
				if (e != null && !(e instanceof CancellationException) && first.compareAndSet(null, unwrap(e)))
					cancelAll(futures);
			});
		}
		List<GenerationResult> out = new ArrayList<>(futures.size());
		for (CompletableFuture<GenerationResult> f : futures) {
			try {
				out.add(f.get());
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				cancelAll(futures);
				throw new CompletionException(e);
			} catch (ExecutionException | CancellationException e) {
				Throwable cause = first.get() != null ? first.get() : unwrap(e);
				if (cause instanceof RuntimeException re)
					throw re;
				if (cause instanceof Error err)
					throw err;
				throw new CompletionException(cause);
			}
		}
		return out;
	}

	/** Submits with discarding consumers (batch-eligible) and gathers. */
	public static List<GenerationResult> run(RequestScheduler scheduler, List<InferenceRequest> requests) {
		return gather(submitAll(scheduler::submit, requests, i -> TokenConsumer.discard()));
	}

	static void cancelAll(List<CompletableFuture<GenerationResult>> futures) {
		for (CompletableFuture<GenerationResult> f : futures)
			f.cancel(false);
	}

	private static Throwable unwrap(Throwable e) {
		while ((e instanceof CompletionException || e instanceof ExecutionException) && e.getCause() != null)
			e = e.getCause();
		return e;
	}
}
