package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.GgufReader;

/**
 * The order a SentencePiece vocabulary merges in when its file carries no usable scores. Some converters wrote every
 * score as zero and kept the order in {@code tokenizer.ggml.merges}; with nothing but ties, merging leftmost first gives
 * ids the model was never trained on.
 */
@DisplayName("SentencePiece merge order when every score is zero")
class ZeroScoreMergeOrderTest {

	private static final int MARK = 3, A = 4, C = 6, AB = 7, BC = 8;
	private static final String[] PIECES = { "<unk>", "<s>", "</s>", "\u2581", "a", "b", "c", "ab", "bc" };

	@TempDir
	Path dir;

	private static VocabularyFile vocabulary(float... scores) {
		return new VocabularyFile().string("tokenizer.ggml.model", "llama").strings("tokenizer.ggml.tokens", PIECES)
				.ints("tokenizer.ggml.token_type", 2, 3, 3, 1, 1, 1, 1, 1, 1).floats("tokenizer.ggml.scores", scores)
				.flag("tokenizer.ggml.add_bos_token", false);
	}

	@Test
	@DisplayName("the merges list ranks the pairs, not their position in the text")
	void zeroScoresFollowTheMergesList() throws IOException {
		GgufTokenizer tokenizer = vocabulary(new float[PIECES.length]).strings("tokenizer.ggml.merges", "b c", "a b")
				.load(dir);

		assertThat(tokenizer.encode("abc")).containsExactly(MARK, A, BC);
	}

	@Test
	@DisplayName("any score at all keeps score order, whatever the list says")
	void scoresWinOverTheList() throws IOException {
		float[] scores = { 0, 0, 0, 0, 0, 0, 0, -1, -2 };
		GgufTokenizer tokenizer = vocabulary(scores).strings("tokenizer.ggml.merges", "b c", "a b").load(dir);

		assertThat(tokenizer.encode("abc")).containsExactly(MARK, AB, C);
	}

	@Test
	@DisplayName("without a list, equal scores still merge leftmost first")
	void zeroScoresWithoutAListMergeLeftmostFirst() throws IOException {
		assertThat(vocabulary(new float[PIECES.length]).load(dir).encode("abc")).containsExactly(MARK, AB, C);
	}

	@Test
	@DisplayName("the load log and gguf-info say what ranks the merges")
	void descriptionNamesTheOrder() throws IOException {
		assertThat(describe(vocabulary(new float[PIECES.length]).strings("tokenizer.ggml.merges", "b c")))
				.contains("SentencePiece").contains("ranked by tokenizer.ggml.merges");
		assertThat(describe(vocabulary(0, 0, 0, 0, 0, 0, 0, -1, -2))).contains("ranked by score");
		assertThat(describe(vocabulary(new float[PIECES.length]))).contains("leftmost first");
		assertThat(describe(new VocabularyFile().string("tokenizer.ggml.model", "gpt2")
				.string("tokenizer.ggml.pre", "qwen2").strings("tokenizer.ggml.merges", "b c"))).contains("merges=1")
				.contains("pre-split=qwen2");
		assertThat(describe(new VocabularyFile().string("tokenizer.ggml.model", "gpt2").string("tokenizer.ggml.pre", "tekken")))
				.contains("'tekken'");
		assertThat(describe(new VocabularyFile().string("tokenizer.ggml.model", "bert"))).isNull();
	}

	private String describe(VocabularyFile vocabulary) throws IOException {
		try (GgufReader r = vocabulary.open(dir)) {
			return GgufTokenizer.describe(r);
		}
	}
}
