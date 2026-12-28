package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.kvcache.ServeScheduleOptions;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/** A cancelled request stops at its next token on every generation path, and only that request. */
class GenerationCancelTest {

	private static final int MAX_TOKENS = 400;

	private final CountingPipeline pipeline = new CountingPipeline();
	private final KVCacheManager kvCache = new KVCacheManager(new GpuKVCache(64L * 1024 * 1024), new CpuKVCache(1000));
	private final GenerationLoop loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), pipeline, kvCache);
	private RequestScheduler scheduler;

	@AfterEach
	void tearDown() {
		if (scheduler != null)
			scheduler.shutdown();
	}

	@Test
	void single_request_stops_and_releases_its_kv() {
		InferenceRequest req = request(MAX_TOKENS);
		GenerationResult r = loop.generate(req, new CancelAfter(3));

		assertThat(r.stopReason()).isEqualTo(GenerationResult.StopReason.CANCELLED);
		assertThat(r.generatedTokens()).isEqualTo(3);
		assertThat(pipeline.evicted).contains(req.requestId());
	}

	@Test
	void cancelled_session_keeps_its_prompt_for_the_next_turn() {
		InferenceRequest req = InferenceRequest.ofSession("chat-1", "tinyllama", List.of(ChatMessage.user("hello there")),
				SamplingParams.defaults().withMaxTokens(MAX_TOKENS), RequestPriority.NORMAL);
		GenerationResult r = loop.generate(req, new CancelAfter(1));

		assertThat(r.stopReason()).isEqualTo(GenerationResult.StopReason.CANCELLED);
		assertThat(kvCache.prefixEntry("chat-1")).hasValueSatisfying(t -> assertThat(t).hasSize(r.promptTokens()));
	}

	@Test
	void static_batch_stops_only_the_cancelled_request() {
		List<GenerationResult> r = loop.generateBatch(List.of(new BatchEntry(request(12), new CancelAfter(2)),
				new BatchEntry(request(12), TokenConsumer.discard())));

		assertThat(r.get(0).stopReason()).isEqualTo(GenerationResult.StopReason.CANCELLED);
		assertThat(r.get(0).generatedTokens()).isEqualTo(2);
		assertThat(r.get(1).stopReason()).isEqualTo(GenerationResult.StopReason.MAX_TOKENS);
		assertThat(r.get(1).generatedTokens()).isEqualTo(12);
	}

	@Test
	void continuous_schedule_stops_only_the_cancelled_request() throws Exception {
		scheduler = new RequestScheduler(8, loop, BatchConfig.of(4, 20), ServeScheduleOptions.parse("continuous"));
		CompletableFuture<GenerationResult> gone = scheduler.submit(request(MAX_TOKENS), new CancelAfter(2));
		CompletableFuture<GenerationResult> stays = scheduler.submit(request(12), TokenConsumer.discard());

		assertThat(gone.get(20, TimeUnit.SECONDS).stopReason()).isEqualTo(GenerationResult.StopReason.CANCELLED);
		assertThat(gone.get().generatedTokens()).isEqualTo(2);
		assertThat(stays.get(20, TimeUnit.SECONDS).generatedTokens()).isEqualTo(12);
	}

	@Test
	void cancelling_the_future_stops_the_work_on_both_schedules() throws Exception {
		for (String schedule : List.of("static", "continuous")) {
			scheduler = new RequestScheduler(8, loop, BatchConfig.of(4, 20), ServeScheduleOptions.parse(schedule));
			pipeline.stepMillis = 5;
			CompletableFuture<GenerationResult> f = scheduler.submit(request(MAX_TOKENS), TokenConsumer.discard());
			int before = pipeline.calls.get();
			while (pipeline.calls.get() < before + 5)
				Thread.sleep(2);
			f.cancel(false);
			pipeline.assertGoesIdle();
			scheduler.shutdown();
		}
	}

	@Test
	void continuous_schedule_drops_a_request_cancelled_during_its_prefill() throws Exception {
		GenerationLoop smallChunks = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), pipeline, kvCache,
				PrefillMode.BATCHED, 2);
		scheduler = new RequestScheduler(8, smallChunks, BatchConfig.of(4, 0), ServeScheduleOptions.parse("continuous"));
		pipeline.stepMillis = 5;
		InferenceRequest longPrompt = InferenceRequest.ofSession("chat-2", "tinyllama",
				List.of(ChatMessage.user("word ".repeat(400))), SamplingParams.defaults().withMaxTokens(4),
				RequestPriority.NORMAL);
		CompletableFuture<GenerationResult> f = scheduler.submit(longPrompt, TokenConsumer.discard());
		while (pipeline.calls.get() < 5)
			Thread.sleep(2);
		f.cancel(false);

		pipeline.assertGoesIdle();
		assertThat(pipeline.calls.get()).as("prompt positions computed").isLessThan(300);
		assertThat(kvCache.prefixEntry("chat-2")).as("a partly computed prompt is not kept").isEmpty();
	}

	@Test
	void continuous_schedule_never_starts_a_request_cancelled_while_waiting() throws Exception {
		scheduler = new RequestScheduler(8, loop, BatchConfig.of(1, 0), ServeScheduleOptions.parse("continuous"));
		pipeline.stepMillis = 5;
		CompletableFuture<GenerationResult> first = scheduler.submit(request(40), TokenConsumer.discard());
		CompletableFuture<GenerationResult> waiting = scheduler.submit(request(MAX_TOKENS), new CancelAfter(0));

		assertThat(waiting.get(20, TimeUnit.SECONDS).generatedTokens()).isZero();
		assertThat(waiting.get().stopReason()).isEqualTo(GenerationResult.StopReason.CANCELLED);
		assertThat(first.get(20, TimeUnit.SECONDS).generatedTokens()).isEqualTo(40);
	}

	private static InferenceRequest request(int maxTokens) {
		return InferenceRequest.of("tinyllama", List.of(ChatMessage.user("hi")),
				SamplingParams.defaults().withMaxTokens(maxTokens), RequestPriority.NORMAL);
	}

	/** Reports cancelled once {@code n} tokens have arrived; joins batches. */
	private static final class CancelAfter implements TokenConsumer {
		private final int n;
		private int seen;

		CancelAfter(int n) {
			this.n = n;
		}

		@Override
		public void onToken(String piece, int tokenId, int position) {
			seen++;
		}

		@Override
		public boolean cancelled() {
			return seen >= n;
		}

		@Override
		public boolean batchEligible() {
			return true;
		}
	}

	/** Always predicts token 42; counts forward calls and can take a while over each. */
	static final class CountingPipeline implements InferencePipeline {
		final AtomicInteger calls = new AtomicInteger();
		final List<String> evicted = new java.util.concurrent.CopyOnWriteArrayList<>();
		volatile int stepMillis;

		@Override
		public float[] forward(String requestId, int[] tokens, int startPos) {
			calls.incrementAndGet();
			if (stepMillis > 0)
				try {
					Thread.sleep(stepMillis);
				} catch (InterruptedException e) {
					Thread.currentThread().interrupt();
				}
			float[] logits = new float[1000];
			logits[42] = 100f;
			return logits;
		}

		@Override
		public void evict(String requestId) {
			evicted.add(requestId);
		}

		@Override
		public int vocabSize() {
			return 1000;
		}

		/** No forward call for 200 ms, within 1.5 s: far less than the seconds the full token budget takes. */
		void assertGoesIdle() throws InterruptedException {
			long deadline = System.nanoTime() + 1_500_000_000L;
			int last;
			do {
				last = calls.get();
				Thread.sleep(200);
			} while (calls.get() != last && System.nanoTime() < deadline);
			assertThat(calls.get()).as("forward calls once nobody waits for the reply").isEqualTo(last);
		}
	}
}
