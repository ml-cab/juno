package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.Map;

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

/**
 * Both sampling fields on the continuous schedule: the choices run in its
 * running set and the bias is applied by the same sampler.
 */
class SamplingFieldsContinuousTest {

	private static RequestScheduler continuous(InferencePipeline pipeline) {
		GenerationLoop loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), pipeline,
				new KVCacheManager(new GpuKVCache(64 * 1024 * 1024), new CpuKVCache(1000)));
		return new RequestScheduler(32, loop, BatchConfig.of(4, 20), ServeScheduleOptions.parse("continuous"));
	}

	private static InferenceRequest request(SamplingParams params) {
		return InferenceRequest.of("m", List.of(ChatMessage.user("pick")), params, RequestPriority.NORMAL);
	}

	@Test
	void choice_i_equals_the_single_request_with_seed_s_plus_i() {
		RequestScheduler scheduler = continuous(new OpenAiChatChoicesTest.FlatPipeline());
		try {
			SamplingParams p = SamplingParams.defaults().withTopK(0).withTopP(1f).withRepetitionPenalty(1f)
					.withTemperature(1f).withMaxTokens(6).withSeed(70L);

			List<GenerationResult> choices = ChoiceFanOut.run(scheduler, ChoiceFanOut.requests(request(p), 3));

			for (int i = 0; i < 3; i++) {
				GenerationResult single = scheduler.submitAndWait(request(p.withSeed(70L + i)));
				assertThat(choices.get(i).tokenIds()).as("choice " + i).isEqualTo(single.tokenIds());
			}
			assertThat(choices.get(0).tokenIds()).isNotEqualTo(choices.get(1).tokenIds());
		} finally {
			scheduler.shutdown();
		}
	}

	@Test
	void minus_one_hundred_bans_the_greedy_token() {
		RequestScheduler scheduler = continuous(new StubInferencePipeline());
		try {
			SamplingParams greedy = SamplingParams.deterministic().withMaxTokens(3);
			GenerationResult biased = scheduler.submitAndWait(
					request(greedy.withLogitBias(Map.of(StubInferencePipeline.DEFAULT_TOKEN, -100f))));

			assertThat(scheduler.submitAndWait(request(greedy)).tokenIds())
					.contains(StubInferencePipeline.DEFAULT_TOKEN);
			assertThat(biased.tokenIds()).doesNotContain(StubInferencePipeline.DEFAULT_TOKEN);
		} finally {
			scheduler.shutdown();
		}
	}
}
