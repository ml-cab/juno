/*
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import cab.ml.juno.node.GgufReader;

/**
 * Token-id parity of {@link WordPieceTokenizer} on the three supported encoder vocabularies, against reference
 * ids produced by a second engine on the same files ({@code resources/embeddings/<model-id>.ids.tsv}, every
 * text of {@code corpus.tsv} that fits the model's context).
 *
 * <p>The files are looked up in the model directory (system property {@code juno.models.dir}, else
 * {@code JUNO_MODELS_DIR}, else {@code ~/.cache/juno/models}) flat, as the model store keeps them; a missing file skips
 * its case.
 */
@DisplayName("WordPiece parity on real encoder vocabularies")
class WordPieceTokenizerParityLiveTest {

	static Path modelsDir() {
		String p = System.getProperty("juno.models.dir");
		if (p == null || p.isBlank())
			p = System.getenv("JUNO_MODELS_DIR");
		if (p == null || p.isBlank())
			return Path.of(System.getProperty("user.home"), ".cache", "juno", "models");
		return Path.of(p);
	}

	static Map<String, String> tsv(String resource) throws IOException {
		Map<String, String> out = new LinkedHashMap<>();
		try (InputStream in = WordPieceTokenizerParityLiveTest.class.getResourceAsStream("/embeddings/" + resource)) {
			assertThat(in).as(resource).isNotNull();
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
				if (line.isEmpty())
					continue;
				int tab = line.indexOf('\t');
				out.put(line.substring(0, tab), line.substring(tab + 1));
			}
		}
		return out;
	}

	@ParameterizedTest(name = "{0}")
	@CsvSource({ "nomic-embed-text-v1.5, nomic-embed-text-v1.5.Q8_0.gguf",
			"bge-small-en-v1.5, bge-small-en-v1.5-q8_0.gguf",
			"all-minilm-l6-v2, all-MiniLM-L6-v2-Q8_0.gguf" })
	void idsMatchReference(String modelId, String relativeFile) throws Exception {
		Path file = modelsDir().resolve(relativeFile);
		assumeTrue(Files.exists(file), "model file not present: " + file);
		Map<String, String> texts = tsv("corpus.tsv");
		Map<String, String> expected = tsv(modelId + ".ids.tsv");
		assertThat(expected).isNotEmpty();
		try (GgufReader r = GgufReader.open(file)) {
			WordPieceTokenizer tok = WordPieceTokenizer.load(r);
			for (Map.Entry<String, String> e : expected.entrySet()) {
				int[] want = Arrays.stream(e.getValue().split(",")).mapToInt(Integer::parseInt).toArray();
				assertThat(tok.encode(texts.get(e.getKey()))).as(modelId + " " + e.getKey()).containsExactly(want);
			}
		}
	}
}
