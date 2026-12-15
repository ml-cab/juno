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
 * Bidirectional attention within a symmetric window, for inputs stacked in one row block (ModernBERT's local layers):
 * row {@code i} of segment {@code [a, b)} attends to rows {@code j} of that segment with {@code |i - j| <= half}.
 * Per row and head: dot products scaled by {@code 1/sqrt(headDim)}, a float softmax with {@code Math.exp}, the
 * weighted sum of values; rows spread over {@link CpuThreads}. A row's result depends only on its own window, so it
 * equals the input's result alone and does not depend on the thread count. Cost is linear in the input length.
 */
final class EncoderWindowAttention {

	private EncoderWindowAttention() {
	}

	/** @return {@code [n][heads * headDim]} */
	static float[][] attendSegments(float[][] q, float[][] k, float[][] v, int[] starts, int heads, int headDim,
			int half) {
		int n = q.length;
		float scale = (float) (1.0 / Math.sqrt(headDim));
		float[][] out = new float[n][heads * headDim];
		int[] seg = new int[n];
		for (int s = 0; s < starts.length - 1; s++)
			java.util.Arrays.fill(seg, starts[s], starts[s + 1], s);
		CpuThreads.forEach(n, i -> {
			int a = Math.max(starts[seg[i]], i - half), b = Math.min(starts[seg[i] + 1], i + half + 1);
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
					float sc = dot * scale;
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
