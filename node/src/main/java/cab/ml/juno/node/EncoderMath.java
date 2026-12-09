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

import java.util.stream.IntStream;

/**
 * The operations a text encoder needs and no decoder has. LayerNorm with bias and the tanh GELU are
 * {@link Phi2TransformerHandler#layerNorm} and {@link Phi2TransformerHandler#gelu}; this class adds
 * attention over a whole sequence and the post-norm residual step.
 */
final class EncoderMath {

	private EncoderMath() {
	}

	private static final jdk.incubator.vector.VectorSpecies<Float> F = jdk.incubator.vector.FloatVector.SPECIES_PREFERRED;

	/** Rows of a batch: input {@code s} owns rows {@code [starts[s], starts[s + 1])}; one input: {@code {0, n}}. */
	static int[] starts(java.util.List<int[]> inputs) {
		int[] starts = new int[inputs.size() + 1];
		for (int s = 0; s < inputs.size(); s++)
			starts[s + 1] = starts[s] + inputs.get(s).length;
		return starts;
	}

	/** Consecutive groups of inputs holding at most {@code maxRows} tokens each (an input longer than that alone). */
	static java.util.List<java.util.List<int[]>> chunks(java.util.List<int[]> inputs, int maxRows) {
		java.util.List<java.util.List<int[]>> out = new java.util.ArrayList<>();
		java.util.List<int[]> cur = new java.util.ArrayList<>();
		int rows = 0;
		for (int[] in : inputs) {
			if (!cur.isEmpty() && rows + in.length > maxRows) {
				out.add(cur);
				cur = new java.util.ArrayList<>();
				rows = 0;
			}
			cur.add(in);
			rows += in.length;
		}
		if (!cur.isEmpty())
			out.add(cur);
		return out;
	}

	/** The rows of {@code x} cut back into one array per input. */
	static java.util.List<float[][]> split(float[][] x, int[] starts) {
		java.util.List<float[][]> out = new java.util.ArrayList<>(starts.length - 1);
		for (int s = 0; s + 1 < starts.length; s++)
			out.add(java.util.Arrays.copyOfRange(x, starts[s], starts[s + 1]));
		return out;
	}

	/**
	 * Bidirectional multi-head attention over one whole sequence: no mask, no KV cache. Head {@code h} reads
	 * columns {@code [h * headDim, (h + 1) * headDim)} of {@code q}, {@code k} and {@code v}; scores are scaled
	 * by {@code 1 / sqrt(headDim)}; softmax subtracts the row maximum.
	 *
	 * @return {@code [n][heads * headDim]}
	 */
	static float[][] attendBidirectional(float[][] q, float[][] k, float[][] v, int heads, int headDim) {
		return attendSegments(q, k, v, new int[] { 0, q.length }, heads, headDim);
	}

	/**
	 * {@link #attendBidirectional} for several inputs stacked in one row block: row {@code i} of segment
	 * {@code [starts[s], starts[s + 1])} attends to the rows of its own segment only. A row's result is computed
	 * the same way whatever else is in the block, so it equals the input's result alone. Rows run in parallel;
	 * dot products and the weighted sum use the preferred float vector width.
	 */
	static float[][] attendSegments(float[][] q, float[][] k, float[][] v, int[] starts, int heads, int headDim) {
		int n = q.length;
		int width = heads * headDim;
		float scale = (float) (1.0 / Math.sqrt(headDim));
		int[] seg = new int[n];
		for (int s = 0; s + 1 < starts.length; s++)
			java.util.Arrays.fill(seg, starts[s], starts[s + 1], s);
		float[][] out = new float[n][width];
		IntStream range = IntStream.range(0, n);
		(n >= 32 ? range.parallel() : range).forEach(i -> {
			int a = starts[seg[i]], b = starts[seg[i] + 1];
			float[] scores = new float[b - a];
			float[] qi = q[i];
			float[] oi = out[i];
			int lanes = F.length();
			int bound = F.loopBound(headDim);
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				float max = Float.NEGATIVE_INFINITY;
				for (int j = a; j < b; j++) {
					float[] kj = k[j];
					jdk.incubator.vector.FloatVector acc = jdk.incubator.vector.FloatVector.zero(F);
					int d = 0;
					for (; d < bound; d += lanes)
						acc = jdk.incubator.vector.FloatVector.fromArray(F, qi, o + d)
								.fma(jdk.incubator.vector.FloatVector.fromArray(F, kj, o + d), acc);
					float dot = acc.reduceLanes(jdk.incubator.vector.VectorOperators.ADD);
					for (; d < headDim; d++)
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
					jdk.incubator.vector.FloatVector wv = jdk.incubator.vector.FloatVector.broadcast(F, w);
					int d = 0;
					for (; d < bound; d += lanes)
						jdk.incubator.vector.FloatVector.fromArray(F, vj, o + d).fma(wv,
								jdk.incubator.vector.FloatVector.fromArray(F, oi, o + d)).intoArray(oi, o + d);
					for (; d < headDim; d++)
						oi[o + d] += w * vj[o + d];
				}
			}
		});
		return out;
	}

	/**
	 * Post-norm residual step of a BERT block: {@code x = LayerNorm(x + delta) * weight + bias}, row by row,
	 * in place on {@code x}.
	 */
	static void addAndNorm(float[][] x, float[][] delta, float[] weight, float[] bias, float eps) {
		for (int i = 0; i < x.length; i++) {
			float[] row = x[i];
			float[] d = delta[i];
			for (int c = 0; c < row.length; c++)
				row[c] += d[c];
			x[i] = Phi2TransformerHandler.layerNorm(row, weight, bias, eps);
		}
	}

	/**
	 * {@code Y = W X + b} for every row of {@code x}: one batched pass over the weight
	 * ({@link Phi2TransformerHandler#sgemmQuantBatch}: weight-stationary for Q8_0, the integer GEMM where the
	 * CPU kernels apply, per row otherwise).
	 *
	 * @param w    {@code [rows][cols]} weight in any GGUF type the CPU matmul reads
	 * @param bias {@code [rows]}, or {@code null}
	 * @return {@code [x.length][rows]}
	 */
	static float[][] linear(GgufReader.QuantizedTensor w, float[][] x, int rows, int cols, float[] bias) {
		float[][] y = new float[x.length][rows];
		Phi2TransformerHandler.sgemmQuantBatch(w, x, y, 0, rows, cols);
		if (bias != null)
			for (float[] row : y)
				for (int r = 0; r < rows; r++)
					row[r] += bias[r];
		return y;
	}

	/**
	 * @throws IllegalArgumentException when the input is empty, longer than the context, or names an id
	 *                                  outside the vocabulary
	 */
	static void requireInput(int[] ids, int contextLength, int vocab) {
		if (ids.length == 0)
			throw new IllegalArgumentException("Encoder input is empty");
		if (ids.length > contextLength)
			throw new IllegalArgumentException("Encoder input has " + ids.length + " tokens; this model reads at most "
					+ contextLength);
		for (int id : ids)
			if (id < 0 || id >= vocab)
				throw new IllegalArgumentException("Token id " + id + " is outside the vocabulary of " + vocab);
	}


	/**
	 * Rotates every head of every row in place, row {@code i} at position {@code i}. {@code SPLIT_HALF} pairs
	 * {@code (x[j], x[j + headDim/2])}, {@code ADJACENT} pairs {@code (x[2j], x[2j+1])}; pair {@code j} turns
	 * by {@code pos * theta^(-2j/headDim)} in both ({@link RopeTable}).
	 */
	static void rope(float[][] x, int heads, int headDim, float theta, RopePairing pairing) {
		int[] positions = new int[x.length];
		for (int i = 0; i < positions.length; i++)
			positions[i] = i;
		rope(x, positions, heads, headDim, theta, pairing);
	}

	/** {@link #rope(float[][], int, int, float, RopePairing)} with row {@code i} at {@code positions[i]}. */
	static void rope(float[][] x, int[] positions, int heads, int headDim, float theta, RopePairing pairing) {
		RopeTable table = RopeTable.of(headDim, theta);
		int half = headDim / 2;
		for (int i = 0; i < x.length; i++) {
			int pos = positions[i];
			float[] blk = table.block(pos);
			int r = table.rowOffset(pos);
			float[] row = x[i];
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				for (int j = 0; j < half; j++) {
					float c = blk[r + 2 * j], s = blk[r + 2 * j + 1];
					int ia = pairing == RopePairing.SPLIT_HALF ? o + j : o + 2 * j;
					int ib = pairing == RopePairing.SPLIT_HALF ? o + j + half : o + 2 * j + 1;
					float a = row[ia], b = row[ib];
					row[ia] = a * c - b * s;
					row[ib] = a * s + b * c;
				}
			}
		}
	}

	/** Columns {@code [from, from + width)} of every row. */
	static float[][] columns(float[][] x, int from, int width) {
		float[][] out = new float[x.length][];
		for (int i = 0; i < x.length; i++)
			out[i] = java.util.Arrays.copyOfRange(x[i], from, from + width);
		return out;
	}
}
