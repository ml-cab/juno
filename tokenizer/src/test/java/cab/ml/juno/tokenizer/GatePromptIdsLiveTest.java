package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import cab.ml.juno.node.GgufReader;

/**
 * The prompts of the throughput sweep and of the LoRA gate keep the ids they had before zero-score files merged by their
 * list, so published throughput readings stay comparable. The ids in {@code token-ids/gate-prompts.tsv} are Juno's own from
 * before that change: a pin, not an expectation of what is right. One of the LoRA gate's four training phrases did change,
 * by two tokens; the file names it and pins its new ids.
 */
@DisplayName("Gate prompts keep their token ids")
class GatePromptIdsLiveTest {

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "Phi-3.5-mini-instruct-Q4_K_M.gguf",
			"qwen2.5-3b-instruct-q4_k_m.gguf", "mistral-7b-instruct-v0.1-q4_k_m.gguf" })
	void idsAreUnchanged(String file) throws IOException {
		Path model = WordPieceTokenizerParityLiveTest.modelsDir().resolve(file);
		assumeTrue(Files.exists(model), "model file not present: " + model);
		List<String[]> prompts = TokenIdParityLiveTest.rows("gate-prompts.tsv").stream().filter(f -> f[0].equals(file))
				.toList();
		assertThat(prompts).isNotEmpty();
		try (GgufReader r = GgufReader.open(model)) {
			GgufTokenizer tokenizer = GgufTokenizer.load(r);
			for (String[] f : prompts)
				assertThat(tokenizer.encode(f[2].translateEscapes())).as(f[1])
						.containsExactly(Stream.of(f[3].split(",")).mapToInt(Integer::parseInt).toArray());
		}
	}
}
