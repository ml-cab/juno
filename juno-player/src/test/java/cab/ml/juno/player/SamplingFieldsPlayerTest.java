package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.coordinator.SamplingFieldOptions;
import cab.ml.juno.coordinator.SamplingFieldOptions.ChoicesStream;
import cab.ml.juno.sampler.SamplingParams;

/**
 * The sampling-field flags on the launcher, the facade's bias check, and the
 * vision endpoint's mapping: each surface either honours logit bias or refuses
 * it, never drops it.
 */
class SamplingFieldsPlayerTest {

	private static final String[] STATICS = { "maxBiasEntries", "maxChoices", "choicesStream",
			"samplingFieldOptions" };

	@AfterEach
	void resetConsoleMain() throws Exception {
		for (String name : STATICS) {
			Field f = ConsoleMain.class.getDeclaredField(name);
			f.setAccessible(true);
			f.set(null, null);
		}
	}

	private static SamplingFieldOptions parse(String... args) throws Throwable {
		Method m = ConsoleMain.class.getDeclaredMethod("parseArgs", String[].class);
		m.setAccessible(true);
		try {
			m.invoke(null, (Object) args);
		} catch (InvocationTargetException e) {
			throw e.getCause();
		}
		return ConsoleMain.samplingFieldOptions();
	}

	@Test
	void launcher_parses_the_three_flags() throws Throwable {
		SamplingFieldOptions o = parse("--max-bias-entries", "12", "--max-choices", "3", "--choices-stream",
				"sequential");

		assertThat(o).isEqualTo(SamplingFieldOptions.of(12, 3, ChoicesStream.SEQUENTIAL));
	}

	@Test
	void launcher_rejects_invalid_values_naming_the_flag() {
		assertThatThrownBy(() -> parse("--max-choices", "0")).hasMessageContaining("--max-choices");
		assertThatThrownBy(() -> parse("--max-bias-entries", "x")).hasMessageContaining("--max-bias-entries");
		assertThatThrownBy(() -> parse("--choices-stream", "random")).hasMessageContaining("--choices-stream");
	}

	@Test
	void facade_refuses_a_bias_outside_the_vocabulary_or_over_the_limit() {
		SamplingParams p = SamplingParams.defaults().withLogitBias(Map.of(10, 1f, 99, -100f));

		JunoPlayer.requireSamplingFields(p, SamplingFieldOptions.defaults(), 100);
		JunoPlayer.requireSamplingFields(SamplingParams.defaults(), SamplingFieldOptions.of(0, 1,
				ChoicesStream.INTERLEAVED), 1);
		assertThatThrownBy(() -> JunoPlayer.requireSamplingFields(p, SamplingFieldOptions.defaults(), 99))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("99");
		assertThatThrownBy(() -> JunoPlayer.requireSamplingFields(p,
				SamplingFieldOptions.of(1, 16, ChoicesStream.INTERLEAVED), 100))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("maxBiasEntries");
		assertThatThrownBy(() -> JunoPlayer.requireSamplingFields(p,
				SamplingFieldOptions.of(0, 16, ChoicesStream.INTERLEAVED), 100))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("turned off");
	}

	@Test
	void facade_choices_are_bounded_by_max_choices() {
		JunoPlayer.requireChoices(1, SamplingFieldOptions.defaults());
		JunoPlayer.requireChoices(16, SamplingFieldOptions.defaults());
		assertThatThrownBy(() -> JunoPlayer.requireChoices(0, SamplingFieldOptions.defaults()))
				.isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> JunoPlayer.requireChoices(17, SamplingFieldOptions.defaults()))
				.hasMessageContaining("maxChoices");
		assertThatThrownBy(() -> JunoPlayer.requireChoices(2, SamplingFieldOptions.of(300, 1,
				ChoicesStream.INTERLEAVED))).hasMessageContaining("at most 1");
	}

	@Test
	void vision_refuses_n_above_one_in_the_request_shape() throws Exception {
		var req = new ObjectMapper().readValue("""
				{"model":"m","messages":[{"role":"user","content":"hi"}],"n":2}
				""", VisionChatHandler.VisionChatRequest.class);
		assertThat(VisionChatHandler.choicesError(req)).contains("n must be 1").contains("/v1/chat/completions");
		var one = new ObjectMapper().readValue("""
				{"model":"m","messages":[{"role":"user","content":"hi"}],"n":1}
				""", VisionChatHandler.VisionChatRequest.class);
		assertThat(VisionChatHandler.choicesError(one)).isNull();
	}

	@Test
	void vision_maps_logit_bias_into_the_sampling_parameters() throws Exception {
		var req = new ObjectMapper().readValue("""
				{"model":"m","messages":[{"role":"user","content":"hi"}],"logit_bias":{"7":-100}}
				""", VisionChatHandler.VisionChatRequest.class);

		var bias = VisionChatHandler.buildSampling(req, 300, 100).logitBias();

		assertThat(bias.size()).isEqualTo(1);
		assertThat(bias.tokenId(0)).isEqualTo(7);
		assertThatThrownBy(() -> VisionChatHandler.buildSampling(req, 300, 7))
				.hasMessageContaining("logit_bias");
	}
}
