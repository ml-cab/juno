package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import cab.ml.juno.node.GgufReader;

/**
 * Token-id parity of {@link GgufTokenizer} on every generation model's vocabulary: each text of
 * {@code resources/token-ids/corpus.tsv} must encode to the ids the model was trained on. The expected ids come from a
 * source independent of Juno (a second engine on the same file, the same model's file with its merge scores, or the
 * published tokenizer), chosen per vocabulary; {@code files.tsv} says which file holds which vocabulary.
 *
 * <p>Lines listed in {@code known-divergences.tsv} are not compared here: Juno encodes them differently on purpose, and
 * {@link KnownTokenIdDivergenceLiveTest} pins what it produces.
 *
 * <p>The files are looked up in the model directory ({@link WordPieceTokenizerParityLiveTest#modelsDir()}), by the path
 * {@code files.tsv} gives or by name alone; a missing file skips its case.
 */
@DisplayName("Token-id parity on real generation vocabularies")
class TokenIdParityLiveTest {

	/** One model file of {@code files.tsv} with the metadata its opening BOS follows. */
	record ModelFile(String path, String vocabulary, boolean addBos, int bosId) {

		static Stream<ModelFile> all() throws IOException {
			return rows("files.tsv").stream().filter(f -> !f[1].equals("-"))
					.map(f -> new ModelFile(f[0], f[1], !f[10].equals("false"), f[11].equals("-") ? -1 : Integer.parseInt(f[11])));
		}

		/** The file in the model directory, or {@code null}. */
		Path locate() {
			Path dir = WordPieceTokenizerParityLiveTest.modelsDir();
			return Stream.of(dir.resolve(path), dir.resolve(Path.of(path).getFileName())).filter(Files::exists).findFirst()
					.orElse(null);
		}

		GgufTokenizer load() throws IOException {
			Path file = locate();
			assumeTrue(file != null, "model file not present: " + path);
			try (GgufReader r = GgufReader.open(file)) {
				return GgufTokenizer.load(r);
			}
		}

		/** The fixtures carry no opening BOS; a file that asks for one gets it once. */
		int[] withBos(int[] ids) {
			return !addBos || ids.length > 0 && ids[0] == bosId ? ids
					: IntStream.concat(IntStream.of(bosId), Arrays.stream(ids)).toArray();
		}

		@Override
		public String toString() {
			return path + " (" + vocabulary + ")";
		}
	}

	static List<String[]> rows(String resource) throws IOException {
		List<String[]> out = new ArrayList<>();
		try (InputStream in = TokenIdParityLiveTest.class.getResourceAsStream("/token-ids/" + resource)) {
			assertThat(in).as(resource).isNotNull();
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n"))
				if (!line.isEmpty() && !line.startsWith("#"))
					out.add(line.split("\t", -1));
		}
		return out;
	}

	/** Text id to text. */
	static Map<String, String> corpus() throws IOException {
		Map<String, String> out = new LinkedHashMap<>();
		for (String[] f : rows("corpus.tsv"))
			out.put(f[0], f[1].translateEscapes());
		return out;
	}

	/** Text id to the oracle's ids for this file, the opening BOS included when the file asks for one. */
	static Map<String, int[]> expected(ModelFile model) throws IOException {
		Map<String, int[]> out = new LinkedHashMap<>();
		for (String[] f : rows("expected/" + model.vocabulary() + ".ids.tsv"))
			out.put(f[0], model.withBos(Arrays.stream(f[1].split(",")).mapToInt(Integer::parseInt).toArray()));
		assertThat(out.keySet()).containsExactlyElementsOf(corpus().keySet());
		return out;
	}

	static Stream<ModelFile> files() throws IOException {
		return ModelFile.all();
	}

	@ParameterizedTest(name = "{0}")
	@MethodSource("files")
	void idsMatchTheOracle(ModelFile model) throws Exception {
		GgufTokenizer tokenizer = model.load();
		Map<String, String> corpus = corpus();
		List<String> divergences = rows("known-divergences.tsv").stream().filter(f -> f[0].equals(model.vocabulary()))
				.flatMap(f -> Stream.of(f[2].split(","))).toList();
		List<String> differing = new ArrayList<>();
		expected(model).forEach((id, want) -> {
			if (!divergences.contains(id) && !Arrays.equals(tokenizer.encode(corpus.get(id)), want))
				differing.add(id);
		});
		assertThat(differing).as("corpus lines of " + model + " whose ids differ from the oracle's").isEmpty();
	}
}
