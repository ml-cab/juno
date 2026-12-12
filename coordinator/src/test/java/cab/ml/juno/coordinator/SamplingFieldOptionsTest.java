package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.Map;
import java.util.function.UnaryOperator;

import org.junit.jupiter.api.Test;

import cab.ml.juno.coordinator.SamplingFieldOptions.ChoicesStream;

class SamplingFieldOptionsTest {

	private static final UnaryOperator<String> NONE = k -> null;

	private static UnaryOperator<String> lookup(Map<String, String> m) {
		return m::get;
	}

	@Test
	void defaults_are_300_entries_16_choices_interleaved() {
		SamplingFieldOptions o = SamplingFieldOptions.resolve(null, null, null, NONE, NONE);

		assertThat(o.maxBiasEntries()).isEqualTo(300);
		assertThat(o.maxChoices()).isEqualTo(16);
		assertThat(o.choicesStream()).isEqualTo(ChoicesStream.INTERLEAVED);
		assertThat(SamplingFieldOptions.defaults()).isEqualTo(o);
	}

	@Test
	void flag_beats_property_beats_env_beats_default() {
		var props = lookup(Map.of(SamplingFieldOptions.ENV_MAX_BIAS_ENTRIES, "20", SamplingFieldOptions.ENV_MAX_CHOICES,
				"4"));
		var env = lookup(Map.of(SamplingFieldOptions.ENV_MAX_BIAS_ENTRIES, "30", SamplingFieldOptions.ENV_MAX_CHOICES,
				"5", SamplingFieldOptions.ENV_CHOICES_STREAM, "sequential"));

		SamplingFieldOptions fromFlag = SamplingFieldOptions.resolve(10, null, null, props, env);
		assertThat(fromFlag.maxBiasEntries()).isEqualTo(10);
		assertThat(fromFlag.maxChoices()).isEqualTo(4);
		assertThat(fromFlag.choicesStream()).isEqualTo(ChoicesStream.SEQUENTIAL);

		SamplingFieldOptions fromEnv = SamplingFieldOptions.resolve(null, null, "interleaved", NONE, env);
		assertThat(fromEnv.maxBiasEntries()).isEqualTo(30);
		assertThat(fromEnv.maxChoices()).isEqualTo(5);
		assertThat(fromEnv.choicesStream()).isEqualTo(ChoicesStream.INTERLEAVED);
	}

	@Test
	void zero_entries_and_one_choice_turn_the_fields_off() {
		SamplingFieldOptions o = SamplingFieldOptions.of(0, 1, ChoicesStream.SEQUENTIAL);

		assertThat(o.logitBiasEnabled()).isFalse();
		assertThat(o.multipleChoicesEnabled()).isFalse();
		assertThat(SamplingFieldOptions.defaults().logitBiasEnabled()).isTrue();
		assertThat(SamplingFieldOptions.defaults().multipleChoicesEnabled()).isTrue();
	}

	@Test
	void invalid_values_fail_naming_the_flag() {
		assertThatThrownBy(() -> SamplingFieldOptions.resolve(-1, null, null, NONE, NONE))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("--max-bias-entries");
		assertThatThrownBy(() -> SamplingFieldOptions.resolve(null, 0, null, NONE, NONE))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("--max-choices");
		assertThatThrownBy(() -> SamplingFieldOptions.resolve(null, null, "random", NONE, NONE))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("--choices-stream");
		var badEnv = lookup(Map.of(SamplingFieldOptions.ENV_MAX_CHOICES, "many"));
		assertThatThrownBy(() -> SamplingFieldOptions.resolve(null, null, null, NONE, badEnv))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("--max-choices")
				.hasMessageContaining(SamplingFieldOptions.ENV_MAX_CHOICES);
	}
}
