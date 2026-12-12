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
package cab.ml.juno.node;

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

/**
 * Reranker parity on real files: the reference token ids of every query/document pair
 * ({@code resources/rerank/<model-id>.ids.tsv}, the long pair at the model's context included) are scored and
 * compared with two score sets computed on the same file:
 * <ul>
 * <li>{@code <model-id>.oracle.tsv}, an independent float64 implementation: every score within 0.001 of the
 * oracle's score range (encoders multiply in float, whatever the decoder kernel choice; the second engine, which
 * rounds activations to 8 bits, sits at 0.015 on bge-reranker-base);</li>
 * <li>both the oracle and {@code <model-id>.scores.tsv}, a second engine: the same order of documents within
 * every query that has more than one.</li>
 * </ul>
 * Files are looked up as in {@link EncoderParityLiveTest}; a missing file skips its case.
 */
@DisplayName("Reranker parity on real files")
class RerankParityLiveTest {

	static final double MAX_RANGE_SHARE = 0.001;

	/** pair id -> columns after the id. */
	static List<String[]> rows(String resource) throws IOException {
		List<String[]> out = new ArrayList<>();
		try (InputStream in = RerankParityLiveTest.class.getResourceAsStream("/rerank/" + resource)) {
			assertThat(in).as(resource).isNotNull();
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n"))
				if (!line.isEmpty())
					out.add(line.split("\t", -1));
		}
		return out;
	}

	/** Pairs that share a query in the fixture corpus (pairs.tsv): within each, the order must agree. */
	static final String[][] SAME_QUERY = { { "p01", "p02" }, { "p03", "p04" }, { "p05", "p06" }, { "p07", "p08" },
			{ "p09", "p10" } };

	@ParameterizedTest(name = "{0}")
	@CsvSource({ "bge-reranker-base, bge-reranker-base-Q8_0.gguf",
			"bge-reranker-v2-m3, bge-reranker-v2-m3-Q8_0.gguf",
			"jina-reranker-v2-base-multilingual, jina-reranker-v2-base-multilingual-Q8_0.gguf" })
	void scoresMatchOracleAndOrder(String modelId, String relativeFile) throws Exception {
		Path file = EncoderParityLiveTest.modelsDir().resolve(relativeFile);
		assumeTrue(Files.exists(file), "model file not present: " + file);
		RerankEncoder rr = RerankEncoder.load(file);
		List<String[]> ids = rows(modelId + ".ids.tsv");
		List<String[]> oracle = rows(modelId + ".oracle.tsv");
		List<String[]> second = rows(modelId + ".scores.tsv");
		assertThat(ids).hasSameSizeAs(oracle).hasSameSizeAs(second);
		List<int[]> pairs = new ArrayList<>();
		for (String[] r : ids)
			pairs.add(Arrays.stream(r[1].split(",")).mapToInt(Integer::parseInt).toArray());
		long t0 = System.nanoTime();
		float[] got = rr.score(pairs);
		long ms = (System.nanoTime() - t0) / 1_000_000;

		java.util.Map<String, double[]> by = new java.util.HashMap<>();
		double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
		for (int i = 0; i < ids.size(); i++) {
			assertThat(oracle.get(i)[0]).isEqualTo(ids.get(i)[0]);
			double o = Double.parseDouble(oracle.get(i)[1]);
			double s = Double.parseDouble(second.get(i)[1]);
			by.put(ids.get(i)[0], new double[] { got[i], o, s });
			lo = Math.min(lo, o);
			hi = Math.max(hi, o);
		}
		double range = hi - lo, worst = 0;
		String worstId = "";
		for (var e : by.entrySet()) {
			double d = Math.abs(e.getValue()[0] - e.getValue()[1]);
			if (d > worst) {
				worst = d;
				worstId = e.getKey();
			}
		}
		double share = worst / range;
		System.out.printf("%s: %d pairs in %d ms; max |Juno - oracle| %.5f on %s = %.5f of range %.3f%n", modelId,
				pairs.size(), ms, worst, worstId, share, range);
		assertThat(share).as(modelId + " worst " + worstId).isLessThanOrEqualTo(MAX_RANGE_SHARE);
		for (String[] g : SAME_QUERY) {
			double[] a = by.get(g[0]), b = by.get(g[1]);
			assertThat(Math.signum(a[0] - b[0])).as(modelId + " order " + g[0] + "/" + g[1] + " vs oracle")
					.isEqualTo(Math.signum(a[1] - b[1]));
			assertThat(Math.signum(a[0] - b[0])).as(modelId + " order " + g[0] + "/" + g[1] + " vs second engine")
					.isEqualTo(Math.signum(a[2] - b[2]));
		}
	}
}
