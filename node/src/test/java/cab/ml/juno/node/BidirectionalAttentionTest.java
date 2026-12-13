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

import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@link EncoderMath#attendBidirectional} against a double-precision oracle written from the definition:
 * every token attends to every token (no mask), per head, scaled by 1/sqrt(headDim).
 */
@DisplayName("Bidirectional attention")
class BidirectionalAttentionTest {

	private static final int HEADS = 12;
	private static final int HEAD_DIM = 32;
	private static final int WIDTH = HEADS * HEAD_DIM;

	private static float[][] random(int n, long seed) {
		Random rnd = new Random(seed);
		float[][] m = new float[n][WIDTH];
		for (float[] row : m)
			for (int i = 0; i < WIDTH; i++)
				row[i] = (float) (rnd.nextGaussian() * 2.0);
		return m;
	}

	private static double[][] oracle(float[][] q, float[][] k, float[][] v) {
		int n = q.length;
		double[][] out = new double[n][WIDTH];
		double scale = 1.0 / Math.sqrt(HEAD_DIM);
		for (int h = 0; h < HEADS; h++) {
			int o = h * HEAD_DIM;
			for (int i = 0; i < n; i++) {
				double[] s = new double[n];
				double max = Double.NEGATIVE_INFINITY;
				for (int j = 0; j < n; j++) {
					double dot = 0;
					for (int d = 0; d < HEAD_DIM; d++)
						dot += (double) q[i][o + d] * k[j][o + d];
					s[j] = dot * scale;
					max = Math.max(max, s[j]);
				}
				double sum = 0;
				for (int j = 0; j < n; j++)
					sum += (s[j] = Math.exp(s[j] - max));
				for (int j = 0; j < n; j++)
					for (int d = 0; d < HEAD_DIM; d++)
						out[i][o + d] += s[j] / sum * v[j][o + d];
			}
		}
		return out;
	}

	@ParameterizedTest(name = "n = {0}")
	@ValueSource(ints = { 1, 7, 64, 300, 511, 512, 700 })
	void matchesOracle(int n) {
		float[][] q = random(n, 1), k = random(n, 2), v = random(n, 3);
		float[][] got = EncoderMath.attendBidirectional(q, k, v, HEADS, HEAD_DIM);
		double[][] want = oracle(q, k, v);
		double maxErr = 0, maxAbs = 0;
		for (int i = 0; i < n; i++)
			for (int d = 0; d < WIDTH; d++) {
				maxErr = Math.max(maxErr, Math.abs(got[i][d] - want[i][d]));
				maxAbs = Math.max(maxAbs, Math.abs(want[i][d]));
			}
		// Float accumulation: the bound is relative to the largest output (values reach about 8 here, where
		// one float ulp is about 1e-6); an indexing or scaling error is off by order 1.
		assertThat(maxErr / maxAbs).isLessThanOrEqualTo(1e-5);
	}

	@ParameterizedTest(name = "n = {0}")
	@ValueSource(ints = { 7, 64 })
	@DisplayName("no mask: the first token's output depends on the last token")
	void firstTokenSeesLastToken(int n) {
		float[][] q = random(n, 1), k = random(n, 2), v = random(n, 3);
		float[] before = EncoderMath.attendBidirectional(q, k, v, HEADS, HEAD_DIM)[0].clone();
		v[n - 1][0] += 10f;
		float[] after = EncoderMath.attendBidirectional(q, k, v, HEADS, HEAD_DIM)[0];
		assertThat(after[0]).isNotEqualTo(before[0]);
	}

	@ParameterizedTest(name = "segments {0}")
	@ValueSource(strings = { "0,5", "0,1,9,40", "0,33,64", "0,20,600", "0,530,1100" })
	@DisplayName("segmented: each segment attends only within itself, as if alone")
	void segmentsAreIndependent(String startsCsv) {
		int[] cuts = java.util.Arrays.stream(startsCsv.split(",")).mapToInt(Integer::parseInt).toArray();
		int n = cuts[cuts.length - 1] + 7;
		float[][] q = random(n, 4), k = random(n, 5), v = random(n, 6);
		int[] starts = java.util.Arrays.copyOf(cuts, cuts.length + 1);
		starts[cuts.length] = n;
		float[][] got = EncoderMath.attendSegments(q, k, v, starts, HEADS, HEAD_DIM);
		for (int s = 0; s + 1 < starts.length; s++) {
			int a = starts[s], b = starts[s + 1];
			float[][] alone = EncoderMath.attendBidirectional(java.util.Arrays.copyOfRange(q, a, b),
					java.util.Arrays.copyOfRange(k, a, b), java.util.Arrays.copyOfRange(v, a, b), HEADS, HEAD_DIM);
			for (int i = a; i < b; i++)
				assertThat(got[i]).as("row " + i).containsExactly(alone[i - a]);
		}
	}

	@org.junit.jupiter.api.Test
	@DisplayName("the first call gives the bits of a call after JIT compilation (the exponential included)")
	void coldEqualsWarm() {
		float[][] q = random(21, 7), k = random(21, 8), v = random(21, 9);
		float[][] cold = EncoderMath.attendBidirectional(q, k, v, HEADS, HEAD_DIM);
		float[][] warm = cold;
		for (int i = 0; i < 5_000; i++)
			warm = EncoderMath.attendBidirectional(q, k, v, HEADS, HEAD_DIM);
		for (int i = 0; i < q.length; i++)
			assertThat(warm[i]).as("row " + i).containsExactly(cold[i]);
	}

	@org.junit.jupiter.api.Test
	@DisplayName("the softmax exponential is within 2 ulp-scale of exp on [-87, 0], 0 below, 1 at 0")
	void exponentialAccuracy() {
		double worst = 0;
		for (int i = 0; i <= 870_000; i++) {
			float x = -i / 10_000f;
			double rel = Math.abs(EncoderMath.expScalar(x) - Math.exp(x)) / Math.exp(x);
			worst = Math.max(worst, rel);
		}
		assertThat(worst).as("worst relative error").isLessThan(3e-7);
		assertThat(EncoderMath.expScalar(0f)).isEqualTo(1f);
		assertThat(EncoderMath.expScalar(-88f)).isZero();
		assertThat(EncoderMath.expScalar(Float.NEGATIVE_INFINITY)).isZero();
		float[] row = { 0f, Float.NEGATIVE_INFINITY, -1f, -2f, -3f, -4f, -5f, -6f, -7f, -8f, -9f };
		EncoderMath.softmaxInPlace(row);
		double sum = 0;
		for (float f : row)
			sum += f;
		assertThat(sum).isCloseTo(1.0, org.assertj.core.data.Offset.offset(1e-6));
		assertThat(row[1]).isZero();
	}
}
