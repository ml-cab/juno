package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import cab.ml.juno.tokenizer.TokenIdParityLiveTest.ModelFile;

/**
 * {@link QueuedMerges} against the loop it replaced, on every SentencePiece file in the model directory: the corpus, the
 * opening of its long text, and random runs of the vocabulary's own pieces. The texts are short because the old loop needs
 * seconds for a few thousand words.
 */
@DisplayName("Queued merges equal rescanning merges on real vocabularies")
class QueuedMergesLiveTest {

	private static final int LONG_TEXT = 2000;

	static Stream<ModelFile> sentencePieceFiles() throws IOException {
		List<String> paths = TokenIdParityLiveTest.rows("files.tsv").stream().filter(f -> f[4].equals("llama")).map(f -> f[0])
				.toList();
		return ModelFile.all().filter(f -> paths.contains(f.path()));
	}

	@ParameterizedTest(name = "{0}")
	@MethodSource("sentencePieceFiles")
	void sameIds(ModelFile model) throws Exception {
		GgufTokenizer tokenizer = model.load();
		Map<String, String> texts = TokenIdParityLiveTest.corpus();
		texts.replaceAll((id, text) -> text.substring(0, Math.min(text.length(), LONG_TEXT)));
		Random random = new Random(7);
		for (int i = 0; i < 40; i++)
			texts.put("random-" + i, randomPieces(tokenizer, random));

		List<String> differing = new ArrayList<>();
		texts.forEach((id, text) -> {
			if (!Arrays.equals(RescanningMerges.withoutBos(tokenizer, text, model.addBos()),
					RescanningMerges.encode(tokenizer, text)))
				differing.add(id);
		});
		assertThat(differing).isEmpty();
	}

	private static String randomPieces(GgufTokenizer tokenizer, Random random) {
		return random.ints(60, 3, tokenizer.vocabSize()).mapToObj(tokenizer::decodeToken).collect(Collectors.joining());
	}
}
