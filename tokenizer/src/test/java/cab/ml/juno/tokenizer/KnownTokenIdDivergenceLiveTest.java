package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import cab.ml.juno.tokenizer.TokenIdParityLiveTest.ModelFile;

/**
 * The texts Juno encodes differently from the ids a model was trained on, on purpose. This is not parity: it pins what
 * Juno produces, so a change is noticed, and checks that every line excused from {@link TokenIdParityLiveTest} still
 * differs, so the list cannot outlive its reason.
 *
 * <p>Boundary pieces: a {@code <s>} or {@code </s>} inside a text is merged like ordinary text, not cut out as the
 * control token it names. LoRA training counts tokens across these literals to place its loss mask.
 */
@DisplayName("Known token-id divergences on real generation vocabularies")
class KnownTokenIdDivergenceLiveTest {

	/** Ids of "one", piece, "two" without BOS, for the vocabularies derived from Llama's and from Mistral's. */
	private static final Map<String, int[]> LLAMA = Map.of("<s>", new int[] { 697, 29966, 29879, 29958, 10184 }, "</s>",
			new int[] { 697, 829, 29879, 29958, 10184 });
	private static final Map<String, int[]> MISTRAL = Map.of("<s>", new int[] { 624, 28789, 28713, 28767, 10861 }, "</s>",
			new int[] { 624, 700, 28713, 28767, 10861 });

	/** One row of {@code known-divergences.tsv}. */
	record Divergence(String vocabulary, String cause, List<String> texts) {

		List<String> pieces() {
			return switch (cause) {
			case "boundary piece" -> List.of("<s>", "</s>");
			default -> throw new IllegalStateException("unexplained cause: " + cause);
			};
		}

		ModelFile file() throws IOException {
			ModelFile file = ModelFile.all().filter(f -> f.vocabulary().equals(vocabulary) && f.locate() != null).findFirst()
					.orElse(null);
			assumeTrue(file != null, "no model file present for " + vocabulary);
			return file;
		}

		@Override
		public String toString() {
			return vocabulary + ", " + cause;
		}
	}

	static Stream<Divergence> divergences() throws IOException {
		return TokenIdParityLiveTest.rows("known-divergences.tsv").stream()
				.map(f -> new Divergence(f[0], f[1], List.of(f[2].split(","))));
	}

	@ParameterizedTest(name = "{0}")
	@MethodSource("divergences")
	@DisplayName("the piece is encoded as ordinary text")
	void pieceStaysSplit(Divergence divergence) throws Exception {
		ModelFile file = divergence.file();
		GgufTokenizer tokenizer = file.load();
		boolean mistral = divergence.vocabulary().contains("mistral") || divergence.vocabulary().equals("tinymixtral");
		for (String piece : divergence.pieces())
			assertThat(tokenizer.encode("one" + piece + "two")).as(piece)
					.containsExactly(file.withBos((mistral ? MISTRAL : LLAMA).get(piece)));
	}

	@ParameterizedTest(name = "{0}")
	@MethodSource("divergences")
	@DisplayName("every excused line holds the piece and still differs from the oracle")
	void excusedLinesStillDiffer(Divergence divergence) throws Exception {
		ModelFile file = divergence.file();
		GgufTokenizer tokenizer = file.load();
		Map<String, String> corpus = TokenIdParityLiveTest.corpus();
		Map<String, int[]> oracle = TokenIdParityLiveTest.expected(file);
		for (String id : divergence.texts()) {
			assertThat(divergence.pieces()).as(id).anyMatch(corpus.get(id)::contains);
			assertThat(tokenizer.encode(corpus.get(id))).as(id).isNotEqualTo(oracle.get(id));
		}
	}
}
