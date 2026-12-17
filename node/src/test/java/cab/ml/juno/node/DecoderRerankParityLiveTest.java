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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * Qwen3-Reranker parity on the real file: the reference token ids of every fixture pair
 * ({@code resources/rerank/qwen3-reranker-0.6b.ids.tsv}, the long pair included) are scored and compared with
 * <ul>
 * <li>{@code .oracle.tsv}, an independent float64 decoder on the same file (log-odds of "yes"): every pair within
 * 0.001 of the oracle's score range on the float-activation kernels ({@code -Djuno.cpu.integerKernels=false}),
 * within 0.02 of it on the default integer kernels, which round activations to 8 bits (the bound of the encoder
 * rerankers, {@link RerankParityLiveTest}); the same order of documents within every query. Measured: 0.0007 and
 * 0.016 of the range 18.6; on the integer kernels the scores come out 2 to 5% larger in magnitude;</li>
 * <li>{@code .scores.tsv}, a second engine's probability of "yes": the same order within every query. Its
 * probabilities are printed, not bounded: they sit up to 0.047 from the oracle's on a borderline pair (p08: oracle
 * 0.411, second engine 0.364), as the second engine rounds activations too.</li>
 * </ul>
 * A missing file skips the test.
 */
@DisplayName("Qwen3-Reranker parity on the real file")
class DecoderRerankParityLiveTest {

	static final double MAX_RANGE_SHARE_FLOAT_KERNELS = 0.001;
	static final double MAX_RANGE_SHARE_INTEGER_KERNELS = 0.02;

	@Test
	void logOddsAndOrderMatchOracle() throws Exception {
		Path file = EncoderParityLiveTest.modelsDir().resolve("qwen3-reranker-0.6b-q8_0.gguf");
		assumeTrue(Files.exists(file), "model file not present: " + file);
		assertThat(DecoderRerankScorer.isReranker(file)).isTrue();
		DecoderRerankScorer rr = DecoderRerankScorer.load(file);
		List<String[]> ids = RerankParityLiveTest.rows("qwen3-reranker-0.6b.ids.tsv");
		List<String[]> oracle = RerankParityLiveTest.rows("qwen3-reranker-0.6b.oracle.tsv");
		List<String[]> ref = RerankParityLiveTest.rows("qwen3-reranker-0.6b.scores.tsv");
		List<int[]> pairs = new ArrayList<>();
		for (String[] r : ids)
			pairs.add(Arrays.stream(r[1].split(",")).mapToInt(Integer::parseInt).toArray());
		long t0 = System.nanoTime();
		float[] got = rr.score(pairs);
		long ms = (System.nanoTime() - t0) / 1_000_000;
		Map<String, double[]> by = new HashMap<>();
		double worst = 0, lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
		String worstId = "";
		for (int i = 0; i < ids.size(); i++) {
			assertThat(oracle.get(i)[0]).isEqualTo(ids.get(i)[0]);
			double o = Double.parseDouble(oracle.get(i)[1]);
			double pr = Double.parseDouble(ref.get(i)[1].split(",")[0]);
			lo = Math.min(lo, o);
			hi = Math.max(hi, o);
			by.put(ids.get(i)[0], new double[] { got[i], o, pr });
			System.out.printf("  %-5s %5d tokens  log-odds Juno %+.5f  oracle %+.5f  diff %+.5f  P(yes) second engine %.5f%n",
					ids.get(i)[0], pairs.get(i).length, got[i], o, got[i] - o, pr);
			if (Math.abs(got[i] - o) > worst) {
				worst = Math.abs(got[i] - o);
				worstId = ids.get(i)[0];
			}
		}
		boolean integer = CpuKernelSelection.integerMatVec(8);
		double share = worst / (hi - lo);
		System.out.printf("qwen3-reranker-0.6b (%s kernels): %d pairs in %d ms; max |log-odds Juno - oracle| %.5f on %s"
				+ " = %.5f of range %.3f%n", integer ? "integer" : "float", pairs.size(), ms, worst, worstId, share, hi - lo);
		assertThat(share).as("worst " + worstId)
				.isLessThanOrEqualTo(integer ? MAX_RANGE_SHARE_INTEGER_KERNELS : MAX_RANGE_SHARE_FLOAT_KERNELS);
		for (String[] g : RerankParityLiveTest.SAME_QUERY) {
			double[] a = by.get(g[0]), b = by.get(g[1]);
			assertThat(Math.signum(a[0] - b[0])).as("order " + g[0] + "/" + g[1] + " vs oracle")
					.isEqualTo(Math.signum(a[1] - b[1]));
			assertThat(Math.signum(a[0] - b[0])).as("order " + g[0] + "/" + g[1] + " vs second engine")
					.isEqualTo(Math.signum(a[2] - b[2]));
		}
	}
}
