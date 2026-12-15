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
import static org.assertj.core.api.Assertions.within;

import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** {@link EncoderWindowAttention}: the symmetric window, segment boundaries, and agreement with full attention. */
@DisplayName("EncoderWindowAttention")
class EncoderWindowAttentionTest {

	private static float[][] random(int n, int w, Random r) {
		float[][] x = new float[n][w];
		for (float[] row : x)
			for (int c = 0; c < w; c++)
				row[c] = (float) r.nextGaussian();
		return x;
	}

	/** Row i over rows j of [a, b) with |i - j| <= half, in double. */
	private static double[] naive(float[][] q, float[][] k, float[][] v, int i, int a, int b, int heads, int hd, int half) {
		double[] out = new double[heads * hd];
		int lo = Math.max(a, i - half), hi = Math.min(b, i + half + 1);
		for (int h = 0; h < heads; h++) {
			int o = h * hd;
			double[] s = new double[hi - lo];
			double max = Double.NEGATIVE_INFINITY, sum = 0;
			for (int j = lo; j < hi; j++) {
				double d = 0;
				for (int c = 0; c < hd; c++)
					d += q[i][o + c] * k[j][o + c];
				s[j - lo] = d / Math.sqrt(hd);
				max = Math.max(max, s[j - lo]);
			}
			for (int j = 0; j < s.length; j++)
				sum += (s[j] = Math.exp(s[j] - max));
			for (int j = lo; j < hi; j++)
				for (int c = 0; c < hd; c++)
					out[o + c] += s[j - lo] / sum * v[j][o + c];
		}
		return out;
	}

	@Test
	@DisplayName("each row sees only its window, clipped at its own segment's edges")
	void windowWithinSegments() {
		Random r = new Random(7);
		int heads = 2, hd = 8, half = 3;
		int[] starts = { 0, 5, 17 };
		float[][] q = random(17, heads * hd, r), k = random(17, heads * hd, r), v = random(17, heads * hd, r);
		float[][] got = EncoderWindowAttention.attendSegments(q, k, v, starts, heads, hd, half);
		for (int s = 0; s < 2; s++)
			for (int i = starts[s]; i < starts[s + 1]; i++) {
				double[] want = naive(q, k, v, i, starts[s], starts[s + 1], heads, hd, half);
				for (int c = 0; c < want.length; c++)
					assertThat((double) got[i][c]).as("row " + i).isCloseTo(want[c], within(1e-5));
			}
	}

	@Test
	@DisplayName("a window as wide as the input is full bidirectional attention")
	void wideWindowIsFullAttention() {
		Random r = new Random(11);
		int heads = 3, hd = 16, n = 40;
		float[][] q = random(n, heads * hd, r), k = random(n, heads * hd, r), v = random(n, heads * hd, r);
		float[][] win = EncoderWindowAttention.attendSegments(q, k, v, new int[] { 0, n }, heads, hd, n);
		float[][] full = EncoderMath.attendSegments(q, k, v, new int[] { 0, n }, heads, hd);
		for (int i = 0; i < n; i++)
			for (int c = 0; c < heads * hd; c++)
				assertThat(win[i][c]).isCloseTo(full[i][c], within(1e-5f));
	}

	@Test
	@DisplayName("ModernBERT attends globally on every pattern-th layer from the first, locally otherwise")
	void globalLayers() {
		boolean[] want = { true, false, false, true, false, false, true };
		for (int l = 0; l < want.length; l++)
			assertThat(ModernBertEncoderHandler.global(l, 3)).as("layer " + l).isEqualTo(want[l]);
	}
}
