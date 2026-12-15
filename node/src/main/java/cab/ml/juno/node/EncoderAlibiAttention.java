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

/**
 * Bidirectional attention with symmetric ALiBi (JinaBERT), for inputs stacked in one row block: row {@code i} of a
 * segment attends to every row {@code j} of that segment with score {@code q.k / sqrt(headDim) - slope[h] |i - j|}.
 * Per row and head: a float softmax with {@code Math.exp} and the weighted sum of values; rows spread over
 * {@link CpuThreads}. A row's result depends only on its own segment, so it equals the input's result alone and does
 * not depend on the thread count.
 */
final class EncoderAlibiAttention {

	private EncoderAlibiAttention() {
	}

	/**
	 * The head slopes of the published JinaBERT code: for a power of two {@code n}, {@code s_i = 2^(-8 (i + 1) / n)};
	 * otherwise the slopes of the largest power of two {@code p} below {@code n}, then every other slope of {@code 2p}
	 * (the first {@code n - p}) halved (the published code's correction for 12 heads; plain ALiBi does not halve).
	 */
	static double[] slopes(int n) {
		if (Integer.bitCount(n) == 1)
			return powerOfTwo(n);
		int p = Integer.highestOneBit(n);
		double[] a = powerOfTwo(p), b = slopes(2 * p);
		double[] out = new double[n];
		System.arraycopy(a, 0, out, 0, p);
		for (int i = 0; i < n - p; i++)
			out[p + i] = b[2 * i] / 2;
		return out;
	}

	private static double[] powerOfTwo(int n) {
		double start = Math.pow(2, -Math.pow(2, -(Math.log(n) / Math.log(2) - 3)));
		double[] s = new double[n];
		for (int i = 0; i < n; i++)
			s[i] = start * Math.pow(start, i);
		return s;
	}

	/** @return {@code [n][heads * headDim]} */
	static float[][] attendSegments(float[][] q, float[][] k, float[][] v, int[] starts, int heads, int headDim,
			double[] slopes) {
		int n = q.length;
		float scale = (float) (1.0 / Math.sqrt(headDim));
		float[] slope = new float[heads];
		for (int h = 0; h < heads; h++)
			slope[h] = (float) slopes[h];
		float[][] out = new float[n][heads * headDim];
		int[] seg = new int[n];
		for (int s = 0; s < starts.length - 1; s++)
			java.util.Arrays.fill(seg, starts[s], starts[s + 1], s);
		CpuThreads.forEach(n, i -> {
			int a = starts[seg[i]], b = starts[seg[i] + 1];
			float[] scores = new float[b - a];
			float[] qi = q[i], oi = out[i];
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				float max = Float.NEGATIVE_INFINITY;
				for (int j = a; j < b; j++) {
					float[] kj = k[j];
					float dot = 0f;
					for (int d = 0; d < headDim; d++)
						dot += qi[o + d] * kj[o + d];
					float sc = dot * scale - slope[h] * Math.abs(i - j);
					scores[j - a] = sc;
					if (sc > max)
						max = sc;
				}
				float sum = 0f;
				for (int j = 0; j < scores.length; j++) {
					float e = (float) Math.exp(scores[j] - max);
					scores[j] = e;
					sum += e;
				}
				float inv = 1f / sum;
				for (int j = a; j < b; j++) {
					float w = scores[j - a] * inv;
					float[] vj = v[j];
					for (int d = 0; d < headDim; d++)
						oi[o + d] += w * vj[o + d];
				}
			}
		});
		return out;
	}
}
