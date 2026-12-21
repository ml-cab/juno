package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.GgufReader;

/**
 * A SentencePiece text starts with the word-boundary mark, as the models were trained, whatever
 * {@code tokenizer.ggml.add_space_prefix} says. Files of Mistral 7B v0.1 declare it {@code false}, while the model's own
 * {@code tokenizer.model} adds the mark to every text, one that starts with a space included.
 */
@DisplayName("The word-boundary mark at the start of a SentencePiece text")
class LeadingSpacePrefixTest {

	private static final int MARK = 3, A = 4, MARK_A = 5;

	@TempDir
	Path dir;

	private static VocabularyFile vocabulary() {
		return new VocabularyFile().string("tokenizer.ggml.model", "llama")
				.strings("tokenizer.ggml.tokens", "<unk>", "<s>", "</s>", "\u2581", "a", "\u2581a")
				.ints("tokenizer.ggml.token_type", 2, 3, 3, 1, 1, 1)
				.floats("tokenizer.ggml.scores", 0, 0, 0, -3, -4, -1).flag("tokenizer.ggml.add_bos_token", false);
	}

	@Test
	@DisplayName("true, false and no flag encode alike")
	void theFlagDoesNotMoveIds() throws IOException {
		for (VocabularyFile file : new VocabularyFile[] { vocabulary(),
				vocabulary().flag("tokenizer.ggml.add_space_prefix", true),
				vocabulary().flag("tokenizer.ggml.add_space_prefix", false) }) {
			GgufTokenizer tokenizer = file.load(dir);
			assertThat(tokenizer.encode("a")).containsExactly(MARK_A);
			assertThat(tokenizer.encode(" a")).containsExactly(MARK, MARK_A);
			assertThat(tokenizer.encode("aa")).containsExactly(MARK_A, A);
		}
	}

	@Test
	@DisplayName("the load line says when a file declares false and is not followed")
	void anIgnoredFlagIsNamed() throws IOException {
		assertThat(describe(vocabulary().flag("tokenizer.ggml.add_space_prefix", false)))
				.contains("tokenizer.ggml.add_space_prefix = false");
		assertThat(describe(vocabulary().flag("tokenizer.ggml.add_space_prefix", true))).doesNotContain("add_space_prefix");
		assertThat(describe(vocabulary())).doesNotContain("add_space_prefix");
	}

	private String describe(VocabularyFile vocabulary) throws IOException {
		try (GgufReader r = vocabulary.open(dir)) {
			return GgufTokenizer.describe(r);
		}
	}
}
