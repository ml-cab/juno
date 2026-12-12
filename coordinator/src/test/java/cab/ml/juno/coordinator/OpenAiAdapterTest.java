package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

class OpenAiAdapterTest {

	private static final ObjectMapper JSON = new ObjectMapper();

	@Test
	void frequency_penalty_mapping() {
		assertThat(OpenAiAdapter.repetitionPenaltyFromFrequencyPenalty(0f)).isEqualTo(1.0f);
		assertThat(OpenAiAdapter.repetitionPenaltyFromFrequencyPenalty(2f)).isEqualTo(2.0f);
		assertThat(OpenAiAdapter.repetitionPenaltyFromFrequencyPenalty(1f)).isEqualTo(1.5f);
		assertThat(OpenAiAdapter.repetitionPenaltyFromFrequencyPenalty(-2f)).isEqualTo(1.0f);
	}

	@Test
	void n_validation_accepts_one_to_max_choices() {
		assertThat(OpenAiAdapter.validateCompletionsN(null, 16, false)).isNull();
		assertThat(OpenAiAdapter.validateCompletionsN(1, 16, false)).isNull();
		assertThat(OpenAiAdapter.validateCompletionsN(16, 16, false)).isNull();
		assertThat(OpenAiAdapter.validateCompletionsN(0, 16, false)).contains("n must be");
		assertThat(OpenAiAdapter.validateCompletionsN(17, 16, false)).contains("16").contains("--max-choices");
	}

	@Test
	void n_above_one_is_refused_when_turned_off_or_with_a_session() {
		assertThat(OpenAiAdapter.validateCompletionsN(2, 1, false)).contains("--max-choices 1");
		assertThat(OpenAiAdapter.validateCompletionsN(1, 1, false)).isNull();
		assertThat(OpenAiAdapter.validateCompletionsN(2, 16, true)).contains("x_juno_session_id");
		assertThat(OpenAiAdapter.validateCompletionsN(1, 16, true)).isNull();
	}

	@Test
	void finish_reason_and_id_mapping() {
		assertThat(OpenAiAdapter.toOpenAiFinishReason(GenerationResult.StopReason.EOS_TOKEN)).isEqualTo("stop");
		assertThat(OpenAiAdapter.toOpenAiFinishReason(GenerationResult.StopReason.STOP_TOKEN)).isEqualTo("stop");
		assertThat(OpenAiAdapter.toOpenAiFinishReason(GenerationResult.StopReason.MAX_TOKENS)).isEqualTo("length");
		assertThat(OpenAiAdapter.toOpenAiFinishReason(GenerationResult.StopReason.ERROR)).isEqualTo("error");
		assertThat(OpenAiAdapter.chatCompletionId("550e8400-e29b-41d4-a716-446655440000"))
				.isEqualTo("chatcmpl-550e8400e29b41d4a716446655440000");
	}

	@Test
	void parse_stop_string_and_array() {
		assertThat(OpenAiAdapter.parseStop(null)).isEmpty();
		assertThat(OpenAiAdapter.parseStop(JSON.getNodeFactory().textNode("END"))).containsExactly("END");
		ArrayNode arr = JSON.createArrayNode().add("a").add("b");
		assertThat(OpenAiAdapter.parseStop(arr)).containsExactly("a", "b");
	}

	@Test
	void parse_stop_rejects_too_many() {
		ArrayNode arr = JSON.createArrayNode().add("1").add("2").add("3").add("4").add("5");
		assertThatThrownBy(() -> OpenAiAdapter.parseStop(arr)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void response_format_text_and_json_ok_unknown_rejected() {
		assertThat(OpenAiAdapter.validateResponseFormat(null)).isNull();
		ObjectNode text = JSON.createObjectNode().put("type", "text");
		assertThat(OpenAiAdapter.validateResponseFormat(text)).isNull();
		ObjectNode json = JSON.createObjectNode().put("type", "json_object");
		assertThat(OpenAiAdapter.validateResponseFormat(json)).isNull();
		ObjectNode xml = JSON.createObjectNode().put("type", "xml");
		assertThat(OpenAiAdapter.validateResponseFormat(xml)).contains("not supported");
	}
}
