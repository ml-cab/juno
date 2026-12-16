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
	 * the same way whatever else is in the block, whatever the thread count and before or after JIT compilation,
	 * so it equals the input's result alone.
	 *
	 * <p>Per segment and head, attention is two products on {@link EncoderGemm}: the scores
	 * {@code S = (Q / sqrt(headDim)) K^T} (the head's keys as the weight), a softmax per row, then
	 * {@code O = P V} (the head's values, transposed, as the weight). The softmax subtracts the row maximum and
	 * takes the exponential from exactly specified lane operations (no {@code VectorOperators.EXP}, whose
	 * compiled and interpreted forms differ in the last bits). Peak extra memory: one head's {@code m x m} scores.
	 */
	/** Segments shorter than this run row by row ({@link #attendRows}); longer ones as two products per head. */
	static final int ROWWISE_BELOW = 512;

	/**
	 * Attention for the rows {@code rows} (all in segments shorter than {@link #ROWWISE_BELOW}): per row and head, a
	 * dot product per key, a float softmax with {@code Math.exp}, and the weighted sum of values; rows over
	 * {@link CpuThreads}. Fastest for short inputs, where the product path's per-head setup does not pay off.
	 */
	private static void attendRows(float[][] q, float[][] k, float[][] v, int[] starts, int[] seg, int[] rows, int heads,
			int headDim, float[][] out) {
		float scale = (float) (1.0 / Math.sqrt(headDim));
		CpuThreads.forEach(rows.length, r -> {
			int i = rows[r];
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
					for (; d < bound; d += lanes) {
						jdk.incubator.vector.FloatVector qv = jdk.incubator.vector.FloatVector.fromArray(F, qi, o + d);
						jdk.incubator.vector.FloatVector kv = jdk.incubator.vector.FloatVector.fromArray(F, kj, o + d);
						acc = CpuFma.HARDWARE ? qv.fma(kv, acc) : qv.mul(kv).add(acc);
					}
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
					for (; d < bound; d += lanes) {
						jdk.incubator.vector.FloatVector vv = jdk.incubator.vector.FloatVector.fromArray(F, vj, o + d);
						jdk.incubator.vector.FloatVector ov = jdk.incubator.vector.FloatVector.fromArray(F, oi, o + d);
						(CpuFma.HARDWARE ? vv.fma(wv, ov) : vv.mul(wv).add(ov)).intoArray(oi, o + d);
					}
					for (; d < headDim; d++)
						oi[o + d] += w * vj[o + d];
				}
			}
		});
	}

	static float[][] attendSegments(float[][] q, float[][] k, float[][] v, int[] starts, int heads, int headDim) {
		int n = q.length;
		int width = heads * headDim;
		float scale = (float) (1.0 / Math.sqrt(headDim));
		float[][] out = new float[n][width];
		int segments = starts.length - 1;
		int[] seg = new int[n];
		for (int s = 0; s < segments; s++)
			java.util.Arrays.fill(seg, starts[s], starts[s + 1], s);
		int shortRows = 0;
		for (int i = 0; i < n; i++)
			if (starts[seg[i] + 1] - starts[seg[i]] < ROWWISE_BELOW)
				shortRows++;
		if (shortRows > 0) {
			int[] rows = new int[shortRows];
			for (int i = 0, r = 0; i < n; i++)
				if (starts[seg[i] + 1] - starts[seg[i]] < ROWWISE_BELOW)
					rows[r++] = i;
			attendRows(q, k, v, starts, seg, rows, heads, headDim, out);
		}
		int[] longSegs = java.util.stream.IntStream.range(0, segments)
				.filter(s -> starts[s + 1] - starts[s] >= ROWWISE_BELOW).toArray();
		int pairs = longSegs.length * heads;
		// Many (segment, head) pairs: one task each, its products then run inline on that thread (the pool inlines
		// nested calls). Few: one after another, each product spread over the pool. Same bits either way.
		java.util.function.IntConsumer one = sh -> {
				int s = longSegs[sh / heads], h = sh % heads;
				int a = starts[s], m = starts[s + 1] - a;
				int o = h * headDim;
				float[] kh = new float[m * headDim];
				float[] vt = new float[headDim * m];
				float[][] qh = new float[m][headDim];
				for (int j = 0; j < m; j++) {
					float[] kj = k[a + j], vj = v[a + j], qj = q[a + j];
					System.arraycopy(kj, o, kh, j * headDim, headDim);
					for (int d = 0; d < headDim; d++) {
						vt[d * m + j] = vj[o + d];
						qh[j][d] = qj[o + d] * scale;
					}
				}
				float[][] p = EncoderGemm.linear(new EncoderWeight(kh, m, headDim), qh, null);
				CpuThreads.forEach(m, i -> softmaxInPlace(p[i]));
				// (inline when this pair already runs as a pool task)
				float[][] oh = EncoderGemm.linear(new EncoderWeight(vt, headDim, m), p, null);
				for (int i = 0; i < m; i++)
					System.arraycopy(oh[i], 0, out[a + i], o, headDim);
		};
		if (pairs >= 2 * CpuThreads.threads())
			CpuThreads.forEach(pairs, one);
		else
			for (int sh = 0; sh < pairs; sh++)
				one.accept(sh);
		return out;
	}

	private static final jdk.incubator.vector.VectorSpecies<Integer> I = jdk.incubator.vector.IntVector.SPECIES_PREFERRED;
	private static final float LOG2E = 1.44269504088896341f;
	/** ln 2 split in two (Cody-Waite): r = x + m * LN2_HI + m * LN2_LO for m = -n, m * LN2_HI exact for m <= 127. */
	private static final float LN2_HI = 0.693359375f, LN2_LO = -2.12194440e-4f;
	/** Minimax coefficients of (e^r - 1 - r) / r^2 on |r| <= ln2 / 2 (single precision). */
	private static final float EXP_C1 = 5.0000001201e-1f, EXP_C2 = 1.6666665459e-1f, EXP_C3 = 4.1665795894e-2f,
			EXP_C4 = 8.3334519073e-3f, EXP_C5 = 1.3981999507e-3f, EXP_C6 = 1.9875691500e-4f;

	/**
	 * {@code row = exp(row - max) / sum} in place. The exponential, for x = row - max <= 0: x = n ln2 + r with
	 * n = round(x / ln2), a degree-6 polynomial for e^r, then 2^n through the exponent bits; below -87 it is 0. Only
	 * exactly specified lane operations, so interpreted and compiled code give the same bits; lanes are summed in a
	 * fixed order.
	 */
	static void softmaxInPlace(float[] row) {
		int m = row.length, lanes = F.length(), bound = F.loopBound(m);
		float max = Float.NEGATIVE_INFINITY;
		for (float x : row)
			if (x > max)
				max = x;
		float[] lane = new float[lanes];
		jdk.incubator.vector.FloatVector sumAcc = jdk.incubator.vector.FloatVector.zero(F);
		int j = 0;
		for (; j < bound; j += lanes) {
			jdk.incubator.vector.FloatVector x = jdk.incubator.vector.FloatVector.fromArray(F, row, j).sub(max);
			jdk.incubator.vector.VectorMask<Float> under = x.compare(jdk.incubator.vector.VectorOperators.LT, -87f);
			jdk.incubator.vector.FloatVector xc = x.max(-87f);
			jdk.incubator.vector.IntVector ni = (jdk.incubator.vector.IntVector) xc.mul(-LOG2E).add(0.5f)
					.convertShape(jdk.incubator.vector.VectorOperators.F2I, I, 0);
			jdk.incubator.vector.FloatVector nf = (jdk.incubator.vector.FloatVector) ni
					.convertShape(jdk.incubator.vector.VectorOperators.I2F, F, 0);
			jdk.incubator.vector.FloatVector hi = jdk.incubator.vector.FloatVector.broadcast(F, LN2_HI);
			jdk.incubator.vector.FloatVector r = (CpuFma.HARDWARE ? nf.fma(hi, xc) : nf.mul(hi).add(xc))
					.add(nf.mul(LN2_LO));
			jdk.incubator.vector.FloatVector poly = CpuFma.HARDWARE
					? r.fma(jdk.incubator.vector.FloatVector.broadcast(F, EXP_C6), jdk.incubator.vector.FloatVector.broadcast(F, EXP_C5))
							.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C4))
							.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C3))
							.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C2))
							.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C1))
							.fma(r.mul(r), r.add(1f))
					: r.mul(EXP_C6).add(EXP_C5).mul(r).add(EXP_C4).mul(r).add(EXP_C3).mul(r).add(EXP_C2).mul(r)
							.add(EXP_C1).mul(r.mul(r)).add(r.add(1f));
			jdk.incubator.vector.FloatVector pow2 = (jdk.incubator.vector.FloatVector) ni.neg().add(127)
					.lanewise(jdk.incubator.vector.VectorOperators.LSHL, 23).reinterpretAsFloats();
			jdk.incubator.vector.FloatVector e = poly.mul(pow2).blend(0f, under);
			e.intoArray(row, j);
			sumAcc = e.add(sumAcc);
		}
		jdk.incubator.vector.FloatVector.zero(F).add(sumAcc).intoArray(lane, 0);
		float sum = 0f;
		for (int l = 0; l < lanes; l++)
			sum += lane[l];
		for (; j < m; j++) {
			float e = expScalar(row[j] - max);
			row[j] = e;
			sum += e;
		}
		float inv = 1f / sum;
		for (int i = 0; i < m; i++)
			row[i] *= inv;
	}

	/**
	 * The lane exponential of {@link #softmaxInPlace} as a function, for {@code x <= 0} ({@code 0} below -87): the same
	 * exactly specified steps, so {@link #expScalar} gives the same bits for one value.
	 */
	static jdk.incubator.vector.FloatVector expLanes(jdk.incubator.vector.FloatVector x) {
		jdk.incubator.vector.VectorMask<Float> under = x.compare(jdk.incubator.vector.VectorOperators.LT, -87f);
		jdk.incubator.vector.FloatVector xc = x.max(-87f);
		jdk.incubator.vector.IntVector ni = (jdk.incubator.vector.IntVector) xc.mul(-LOG2E).add(0.5f)
				.convertShape(jdk.incubator.vector.VectorOperators.F2I, I, 0);
		jdk.incubator.vector.FloatVector nf = (jdk.incubator.vector.FloatVector) ni
				.convertShape(jdk.incubator.vector.VectorOperators.I2F, F, 0);
		jdk.incubator.vector.FloatVector hi = jdk.incubator.vector.FloatVector.broadcast(F, LN2_HI);
		jdk.incubator.vector.FloatVector r = (CpuFma.HARDWARE ? nf.fma(hi, xc) : nf.mul(hi).add(xc))
				.add(nf.mul(LN2_LO));
		jdk.incubator.vector.FloatVector poly = CpuFma.HARDWARE
				? r.fma(jdk.incubator.vector.FloatVector.broadcast(F, EXP_C6), jdk.incubator.vector.FloatVector.broadcast(F, EXP_C5))
						.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C4))
						.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C3))
						.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C2))
						.fma(r, jdk.incubator.vector.FloatVector.broadcast(F, EXP_C1))
						.fma(r.mul(r), r.add(1f))
				: r.mul(EXP_C6).add(EXP_C5).mul(r).add(EXP_C4).mul(r).add(EXP_C3).mul(r).add(EXP_C2).mul(r)
						.add(EXP_C1).mul(r.mul(r)).add(r.add(1f));
		jdk.incubator.vector.FloatVector pow2 = (jdk.incubator.vector.FloatVector) ni.neg().add(127)
				.lanewise(jdk.incubator.vector.VectorOperators.LSHL, 23).reinterpretAsFloats();
		return poly.mul(pow2).blend(0f, under);
	}

	/** The lane exponential of {@link #softmaxInPlace} for one value, step for step (the same multiply-adds, {@link CpuFma}; same constants). */
	static float expScalar(float x) {
		if (x < -87f)
			return 0f;
		int ni = (int) (x * -LOG2E + 0.5f);
		float nf = ni;
		float r = CpuFma.fma(nf, LN2_HI, x) + nf * LN2_LO;
		float poly = CpuFma.fma(CpuFma.fma(CpuFma.fma(CpuFma.fma(CpuFma.fma(CpuFma.fma(r, EXP_C6, EXP_C5), r, EXP_C4), r,
				EXP_C3), r, EXP_C2), r, EXP_C1), r * r, r + 1f);
		return poly * Float.intBitsToFloat((127 - ni) << 23);
	}

	/**
	 * Post-norm residual step of a BERT block: {@code x = LayerNorm(x + delta) * weight + bias}, row by row,
	 * in place on {@code x}.
	 */
	static void addAndNorm(float[][] x, float[][] delta, float[] weight, float[] bias, float eps) {
		CpuThreads.forEach(x.length, i -> {
			float[] row = x[i];
			float[] d = delta[i];
			for (int c = 0; c < row.length; c++)
				row[c] += d[c];
			x[i] = Phi2TransformerHandler.layerNorm(row, weight, bias, eps);
		});
	}

	/**
	 * GELU ({@link Phi2TransformerHandler#gelu}, tanh form in double) in place on every value, rows spread over the
	 * CPU pool; each value is the same function of itself, so the result does not depend on the thread count.
	 */
	static void geluInPlace(float[][] u) {
		CpuThreads.forEach(u.length, i -> {
			float[] row = u[i];
			for (int c = 0; c < row.length; c++)
				row[c] = Phi2TransformerHandler.gelu(row[c]);
		});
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
