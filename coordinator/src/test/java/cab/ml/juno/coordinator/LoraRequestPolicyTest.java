package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.lora.LoraSelection;

@DisplayName("x_juno_loras: parsed as [{name, scale}], checked against the served adapters")
class LoraRequestPolicyTest {

	static final ObjectMapper JSON = new ObjectMapper();

	static LoraSelection parse(String json) throws Exception {
		return LoraRequestPolicy.parse(json == null ? null : JSON.readTree(json));
	}

	@Test
	@DisplayName("absent, null or [] is no selection; objects give names and scales (default 1.0), in order")
	void parses() throws Exception {
		assertThat(parse(null)).isEqualTo(LoraSelection.NONE);
		assertThat(parse("null")).isEqualTo(LoraSelection.NONE);
		assertThat(parse("[]")).isEqualTo(LoraSelection.NONE);
		assertThat(parse("[{\"name\":\"billing\"},{\"name\":\"tone\",\"scale\":0.5}]").entries()).containsExactly(
				new LoraSelection.Entry("billing", 1f), new LoraSelection.Entry("tone", 0.5f));
	}

	@Test
	@DisplayName("anything else is refused naming x_juno_loras")
	void refusesShapes() {
		for (String bad : new String[] { "\"billing\"", "[\"billing\"]", "[{\"scale\":1}]", "[{\"name\":1}]",
				"[{\"name\":\"a\",\"scale\":\"x\"}]", "{\"name\":\"a\"}", "[{\"name\":\"a\"},{\"name\":\"a\"}]" })
			assertThatThrownBy(() -> parse(bad)).as(bad).isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining("x_juno_loras");
	}

	@Test
	@DisplayName("a selection on a server without --lora-serve, or naming an adapter it does not serve, is refused")
	void checksServedNames() throws Exception {
		LoraSelection billing = parse("[{\"name\":\"billing\"}]");
		assertThatThrownBy(() -> LoraRequestPolicy.check(billing, List.of()))
				.hasMessageContaining("--lora-serve");
		assertThatThrownBy(() -> LoraRequestPolicy.check(parse("[{\"name\":\"cooking\"}]"), List.of("billing")))
				.hasMessageContaining("cooking").hasMessageContaining("billing");
		LoraRequestPolicy.check(billing, List.of("billing"));
		LoraRequestPolicy.check(LoraSelection.NONE, List.of());
	}
}
