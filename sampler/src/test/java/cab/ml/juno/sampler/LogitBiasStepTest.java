package cab.ml.juno.sampler;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

class LogitBiasStepTest {

	private static final Sampler SAMPLER = Sampler.create();

	private static SamplingParams greedy(Map<Integer, Float> bias) {
		return SamplingParams.deterministic().withLogitBias(bias);
	}

	@Test
	void minus_one_hundred_on_the_argmax_makes_greedy_pick_the_runner_up() {
		float[] logits = { 1f, 9f, 5f, 3f };

		int token = SAMPLER.sample(logits, greedy(Map.of(1, -100f)));

		assertThat(token).isEqualTo(2);
	}

	@Test
	void minus_one_hundred_never_wins_under_stochastic_sampling() {
		SamplingParams params = SamplingParams.defaults().withTopK(0).withTopP(1f).withRepetitionPenalty(1f)
				.withLogitBias(Map.of(0, -100f));
		for (int i = 0; i < 200; i++) {
			float[] logits = { 50f, 0f, 0f };
			assertThat(SAMPLER.sample(logits, params)).isNotZero();
		}
	}

	@Test
	void plus_one_hundred_on_a_low_token_makes_greedy_pick_it() {
		float[] logits = { 1f, 9f, 5f, 3f };

		int token = SAMPLER.sample(logits, greedy(Map.of(0, 100f)));

		assertThat(token).isZero();
	}

	@Test
	void a_token_masked_by_the_grammar_stays_masked_under_plus_one_hundred() {
		GbnfGrammar grammar = GbnfGrammar.parse("root ::= \"a\"");
		List<String> vocab = List.of("<eos>", "a", "b");
		GrammarSession session = GrammarSession.open(grammar,
				id -> vocab.get(id).getBytes(StandardCharsets.UTF_8), 0, vocab.size());
		float[] logits = { 0f, 1f, 2f };

		int token = SAMPLER.sample(logits, greedy(Map.of(2, 100f)), new int[0], null, session);

		assertThat(vocab.get(token)).isEqualTo("a");
	}

	@Test
	void the_step_masks_with_negative_infinity_and_cannot_lift_a_mask() {
		float[] logits = { 2f, Float.NEGATIVE_INFINITY, 3f };
		SamplingParams params = SamplingParams.defaults().withLogitBias(Map.of(0, -100f, 1, 100f, 2, 0.5f));

		float[] out = LogitBiasStep.INSTANCE.apply(logits, params, new int[0]);

		assertThat(out[0]).isEqualTo(Float.NEGATIVE_INFINITY);
		assertThat(out[1]).isEqualTo(Float.NEGATIVE_INFINITY);
		assertThat(out[2]).isEqualTo(3.5f);
	}

	@Test
	void an_empty_bias_returns_the_logits_untouched() {
		float[] logits = { 1f, 2f, 3f };
		SamplingParams params = SamplingParams.defaults();

		float[] out = LogitBiasStep.INSTANCE.apply(logits, params, new int[0]);

		assertThat(out).isSameAs(logits).containsExactly(1f, 2f, 3f);
		assertThat(params.logitBias().isEmpty()).isTrue();
	}

	@Test
	void an_id_beyond_the_logits_is_skipped_rather_than_thrown() {
		float[] logits = { 1f, 2f };
		SamplingParams params = SamplingParams.defaults().withLogitBias(Map.of(5, 3f));

		assertThat(LogitBiasStep.INSTANCE.apply(logits, params, new int[0])).containsExactly(1f, 2f);
	}
}
