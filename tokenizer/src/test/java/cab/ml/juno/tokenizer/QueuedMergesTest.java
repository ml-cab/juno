package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.Random;
import java.util.Set;
import java.util.stream.IntStream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** {@link QueuedMerges} against the loop it replaced, on random vocabularies with many equal scores. */
@DisplayName("Queued merges equal rescanning merges")
class QueuedMergesTest {

	private static final String LETTERS = "abc ";

	@ParameterizedTest(name = "{0} distinct scores")
	@ValueSource(ints = { 1, 2, 5, 1000 })
	void sameIdsOnRandomVocabularies(int distinctScores, @TempDir Path dir) throws IOException {
		Random random = new Random(distinctScores);
		for (int round = 0; round < 25; round++) {
			GgufTokenizer tokenizer = vocabulary(random, distinctScores).load(dir);
			for (int i = 0; i < 40; i++) {
				String text = randomText(random, 1 + random.nextInt(120));
				assertThat(RescanningMerges.withoutBos(tokenizer, text, false)).as("round %d, \"%s\"", round, text)
						.containsExactly(RescanningMerges.encode(tokenizer, text));
			}
		}
	}

	/** Every letter, and up to 80 longer pieces, whose scores are negative, positive or zero. */
	private static VocabularyFile vocabulary(Random random, int distinctScores) {
		Set<String> pieces = new LinkedHashSet<>();
		pieces.add("<unk>");
		LETTERS.chars().forEach(c -> pieces.add(marked((char) c + "")));
		for (int i = 0; i < 80; i++)
			pieces.add(marked(randomText(random, 2 + random.nextInt(5))));
		int n = pieces.size();
		float[] scores = new float[n];
		for (int i = 0; i < n; i++)
			scores[i] = random.nextInt(distinctScores) - distinctScores / 2;
		scores[0] = -1; // not every score is zero: the scores rank, also when they are all equal but this one
		return new VocabularyFile().string("tokenizer.ggml.model", "llama")
				.strings("tokenizer.ggml.tokens", pieces.toArray(String[]::new)).floats("tokenizer.ggml.scores", scores)
				.ints("tokenizer.ggml.token_type", IntStream.range(0, n).map(i -> i == 0 ? 2 : 1).toArray())
				.flag("tokenizer.ggml.add_bos_token", false);
	}

	private static String randomText(Random random, int length) {
		return random.ints(length, 0, LETTERS.length()).collect(StringBuilder::new,
				(s, i) -> s.append(LETTERS.charAt(i)), StringBuilder::append).toString();
	}

	private static String marked(String piece) {
		return piece.replace(' ', '\u2581');
	}
}
