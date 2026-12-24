package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Phi-2 files hold GPT-2's vocabulary and do not say so: no {@code tokenizer.ggml.pre}. The architecture names the
 * vocabulary, so they take GPT-2's split, and the pieces added for runs of spaces and tabs are cut out before it.
 */
@DisplayName("The split of a Phi-2 vocabulary that declares none")
class Phi2VocabularySplitTest {

	/** Ids 0 to 2 are what a file that declares no padding, BOS and EOS token falls back to. */
	private static final int A = 3, B = 4, SPACE = 5, SPACE_B = 6, NEWLINE = 7, TWO_NEWLINES = 8, TWO_SPACES = 9,
			THREE_SPACES = 10, TWO_TABS = 11, IMAGE = 12, TAB = 13;

	@TempDir
	Path dir;

	/** GPT-2's characters for a space, a newline and a tab are U+0120, U+010A and U+0109; added pieces are plain text. */
	private static VocabularyFile vocabulary(String architecture) {
		return new VocabularyFile().string("general.architecture", architecture).string("tokenizer.ggml.model", "gpt2")
				.strings("tokenizer.ggml.tokens", "pad", "bos", "eos", "a", "b", "\u0120", "\u0120b", "\u010A", "\u010A\u010A", "  ", "   ", "\t\t",
						"<|endoftext|>", "\u0109")
				.ints("tokenizer.ggml.token_type", 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4, 3, 1)
				.strings("tokenizer.ggml.merges", "\u010A \u010A", "\u0120 b").flag("tokenizer.ggml.add_bos_token", false);
	}

	@Test
	@DisplayName("a newline run before a word is cut as GPT-2 cuts it, not merged whole")
	void newlineRunsAreSplit() throws IOException {
		assertThat(vocabulary("phi2").load(dir).encode("a\n\nb")).containsExactly(A, NEWLINE, NEWLINE, B);
		assertThat(vocabulary("phi2").string("tokenizer.ggml.pre", "default").load(dir).encode("a\n\nb"))
				.containsExactly(A, NEWLINE, NEWLINE, B);
	}

	@Test
	@DisplayName("a run of spaces or tabs is its added piece, the longest first, and the word after it starts bare")
	void spaceRunsAreCutOut() throws IOException {
		GgufTokenizer tokenizer = vocabulary("phi2").load(dir);

		assertThat(tokenizer.encode("a  b")).containsExactly(A, TWO_SPACES, B);
		assertThat(tokenizer.encode("a    b")).containsExactly(A, THREE_SPACES, SPACE_B);
		assertThat(tokenizer.encode("a b")).containsExactly(A, SPACE_B);
		assertThat(tokenizer.encode("a\t\t\tb ")).containsExactly(A, TWO_TABS, TAB, B, SPACE);
		assertThat(tokenizer.decode(tokenizer.encode("a  b\t\ta"))).isEqualTo("a  b\t\ta");
	}

	@Test
	@DisplayName("image placeholders stay one token each, in front of the split text")
	void imagePlaceholdersKeepTheirPlaces() throws IOException {
		assertThat(vocabulary("phi2").load(dir).encode("<|endoftext|>".repeat(3) + "\n\nb"))
				.containsExactly(IMAGE, IMAGE, IMAGE, NEWLINE, NEWLINE, B);
	}

	@Test
	@DisplayName("the same vocabulary under another architecture keeps the whole-run merge")
	void otherArchitecturesAreUnchanged() throws IOException {
		GgufTokenizer tokenizer = vocabulary("gptneox").load(dir);

		assertThat(tokenizer.encode("a\n\nb")).containsExactly(A, TWO_NEWLINES, B);
		assertThat(tokenizer.encode("a  b")).containsExactly(A, SPACE, SPACE_B);
	}
}
