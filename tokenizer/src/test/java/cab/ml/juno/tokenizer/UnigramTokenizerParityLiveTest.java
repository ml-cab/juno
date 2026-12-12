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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import cab.ml.juno.node.GgufReader;

/**
 * Token-id parity of {@link UnigramTokenizer} on the XLM-RoBERTa reranker vocabularies, against reference ids a
 * second engine produced on the same files: every query/document pair of {@code resources/rerank/<model-id>.pairs.tsv}
 * (the long pair at the model's context included), and texts chosen to exercise the charsmap (full-width forms,
 * ligatures, compatibility characters, combining marks, no-break and ideographic spaces, a zero-width space).
 *
 * <p>Files are looked up in the model directory as {@link WordPieceTokenizerParityLiveTest} does; a missing file
 * skips its case.
 */
@DisplayName("Unigram parity on real reranker vocabularies")
class UnigramTokenizerParityLiveTest {

	/** Normalization texts and the reference ids of their pieces (no special tokens), equal on all three files. */
	static final String[] NORM_TEXTS = { "ＡＢＣ① ﬁ ㎏", "Café  tab\tnew\nline", "  leading and   trailing  ",
			"x y　z", "ǅungla Ⅻ ½ ​zero" };
	static final int[][] NORM_IDS = { { 47457, 418, 809, 5279 }, { 61427, 20928, 3525, 13315 },
			{ 105207, 136, 141037, 214 }, { 1022, 113, 97 }, { 391, 869, 1619, 143, 39198, 78660, 45234 } };

	static List<String[]> rows(String resource) throws IOException {
		List<String[]> out = new ArrayList<>();
		try (InputStream in = UnigramTokenizerParityLiveTest.class.getResourceAsStream("/rerank/" + resource)) {
			assertThat(in).as(resource).isNotNull();
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n"))
				if (!line.isEmpty())
					out.add(line.split("\t", -1));
		}
		return out;
	}

	@ParameterizedTest(name = "{0}")
	@CsvSource({ "bge-reranker-base, bge-reranker-base-Q8_0.gguf",
			"bge-reranker-v2-m3, bge-reranker-v2-m3-Q8_0.gguf",
			"jina-reranker-v2-base-multilingual, jina-reranker-v2-base-multilingual-Q8_0.gguf" })
	void pairIdsMatchReference(String modelId, String relativeFile) throws Exception {
		Path file = WordPieceTokenizerParityLiveTest.modelsDir().resolve(relativeFile);
		assumeTrue(Files.exists(file), "model file not present: " + file);
		List<String[]> pairs = rows(modelId + ".pairs.tsv");
		List<String[]> ids = rows(modelId + ".ids.tsv");
		assertThat(pairs).hasSameSizeAs(ids).hasSizeGreaterThanOrEqualTo(15);
		try (GgufReader r = GgufReader.open(file)) {
			UnigramTokenizer tok = UnigramTokenizer.load(r);
			for (int i = 0; i < pairs.size(); i++) {
				String[] p = pairs.get(i);
				assertThat(ids.get(i)[0]).isEqualTo(p[0]);
				int[] want = Arrays.stream(ids.get(i)[1].split(",")).mapToInt(Integer::parseInt).toArray();
				long t0 = System.nanoTime();
				int[] got = tok.encodePair(p[1], p[2]);
				long micros = (System.nanoTime() - t0) / 1000;
				assertThat(got).as(modelId + " " + p[0]).containsExactly(want);
				if (p[0].equals("long"))
					System.out.printf("%s long pair: %d tokens in %d us%n", modelId, got.length, micros);
			}
			for (int i = 0; i < NORM_TEXTS.length; i++)
				assertThat(tok.tokenize(NORM_TEXTS[i])).as(modelId + " norm " + i).containsExactly(NORM_IDS[i]);
		}
	}
}
