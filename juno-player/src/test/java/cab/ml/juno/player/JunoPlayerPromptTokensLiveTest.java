package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.coordinator.GenerationResult;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

/** The facade tokenizes as the model was trained: TinyLlama's common file keeps its merge order in a list, not in scores. */
@DisplayName("JunoPlayer prompt tokens on a file with zero merge scores")
class JunoPlayerPromptTokensLiveTest {

	private static final String TEXT = "My name is Dima. I am a Java developer.";
	/** The ids the same model's file with merge scores gives, after the opening BOS. */
	private static final int[] IDS = { 1, 1619, 1024, 338, 360, 2946, 29889, 306, 626, 263, 3355, 13897, 29889 };

	@Test
	void promptTokensFollowTheTrainedMergeOrder() throws Exception {
		String dir = System.getenv("JUNO_MODELS_DIR");
		Path model = (dir != null && !dir.isBlank() ? Path.of(dir)
				: Path.of(System.getProperty("user.home"), ".cache", "juno", "models"))
				.resolve("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
		assumeTrue(Files.exists(model), "model file not present: " + model);

		try (JunoPlayer player = JunoPlayer.builder(model).build()) {
			assertThat(player.tokenizer().encode(TEXT)).containsExactly(IDS);
			GenerationResult reply = player.chat(List.of(ChatMessage.user(TEXT)),
					SamplingParams.deterministic().withMaxTokens(1));
			// the turn's markup: "<|user|>\n" before the text, "</s>\n<|assistant|>\n" after it
			assertThat(reply.promptTokens())
					.isEqualTo(player.tokenizer().encode("<|user|>\n" + TEXT + "</s>\n<|assistant|>\n").length);
		}
	}
}
