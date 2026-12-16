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

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/**
 * Float matmul for the text encoders: {@code Y[b] = W X[b] + bias} with {@link EncoderWeight}'s float weights (decoded
 * once at load) and float activations, so it computes the exact product, no activation rounding.
 *
 * <p>An encoder multiplies every weight against hundreds or thousands of rows, so the product is compute-bound, and
 * a fused multiply-add per lane over the preferred float width does more per instruction than the 8-bit integer
 * dots over 128-bit lanes the decoders use (bge-reranker-base on the dev host: matmuls 6.9 s by the integer GEMM,
 * about half by this). Tasks are 4 weight rows by 64 input rows, spread over the CPU pool; the inner block is 4
 * weight rows by 2 input rows, 8 accumulators. An odd last input row, or a last group of fewer than 4 weight rows,
 * runs the same block with a row repeated and its outputs discarded, so every output takes the same instruction
 * sequence wherever it sits: a row's result does not depend on the batch, its position or the thread count.
 * Lanes are summed in a fixed order, then the scalar tail ({@code cols} not a multiple of the lane count), then the
 * bias. As in the integer kernels, no Vector API method is called on an accumulator carried across iterations:
 * accumulators only appear as arguments ({@code a = w.fma(x, a)}) and are read through {@code zero(F).add(a)}. On a
 * CPU without an FMA instruction the block multiplies, then adds ({@link CpuFma}).
 */
final class EncoderGemm {

	private static final VectorSpecies<Float> F = FloatVector.SPECIES_PREFERRED;
	private static final int X_BLOCK = 64;

	private EncoderGemm() {
	}

	/** {@code [x.length][w.rows()]}: {@code W x + bias} per row; {@code bias} may be null. */
	static float[][] linear(EncoderWeight w, float[][] x, float[] bias) {
		int n = x.length, rows = w.rows(), cols = w.cols();
		float[][] y = new float[n][rows];
		if (n == 0)
			return y;
		int rowGroups = (rows + 3) / 4, xGroups = (n + X_BLOCK - 1) / X_BLOCK;
		float[] wd = w.data();
		CpuThreads.forEach(rowGroups * xGroups, task -> {
			int r0 = (task % rowGroups) * 4;
			int x0 = (task / rowGroups) * X_BLOCK, x1 = Math.min(n, x0 + X_BLOCK);
			float[] lanes = new float[8 * F.length()];
			int o0 = r0 * cols, o1 = Math.min(r0 + 1, rows - 1) * cols, o2 = Math.min(r0 + 2, rows - 1) * cols,
					o3 = Math.min(r0 + 3, rows - 1) * cols;
			for (int b = x0; b < x1; b += 2) {
				float[] xa = x[b], xb = x[Math.min(b + 1, x1 - 1)];
				block(wd, o0, o1, o2, o3, xa, xb, cols, lanes);
				for (int k = 0; k < 4 && r0 + k < rows; k++) {
					float s = bias == null ? 0f : bias[r0 + k];
					y[b][r0 + k] = lanes[k] + s;
					if (b + 1 < x1)
						y[b + 1][r0 + k] = lanes[4 + k] + s;
				}
			}
		});
		return y;
	}

	/**
	 * Dots of weight rows at {@code o0..o3} with {@code xa} and {@code xb}; {@code out[0..3]} for {@code xa},
	 * {@code out[4..7]} for {@code xb}, written over the lane scratch.
	 */
	private static void block(float[] w, int o0, int o1, int o2, int o3, float[] xa, float[] xb, int cols, float[] out) {
		int L = F.length();
		int vend = cols - cols % L;
		FloatVector a0 = FloatVector.zero(F), a1 = FloatVector.zero(F), a2 = FloatVector.zero(F), a3 = FloatVector.zero(F);
		FloatVector c0 = FloatVector.zero(F), c1 = FloatVector.zero(F), c2 = FloatVector.zero(F), c3 = FloatVector.zero(F);
		for (int i = 0; i < vend; i += L) {
			FloatVector va = FloatVector.fromArray(F, xa, i);
			FloatVector vb = FloatVector.fromArray(F, xb, i);
			FloatVector w0 = FloatVector.fromArray(F, w, o0 + i);
			FloatVector w1 = FloatVector.fromArray(F, w, o1 + i);
			FloatVector w2 = FloatVector.fromArray(F, w, o2 + i);
			FloatVector w3 = FloatVector.fromArray(F, w, o3 + i);
			if (CpuFma.HARDWARE) {
				a0 = w0.fma(va, a0);
				a1 = w1.fma(va, a1);
				a2 = w2.fma(va, a2);
				a3 = w3.fma(va, a3);
				c0 = w0.fma(vb, c0);
				c1 = w1.fma(vb, c1);
				c2 = w2.fma(vb, c2);
				c3 = w3.fma(vb, c3);
			} else {
				a0 = w0.mul(va).add(a0);
				a1 = w1.mul(va).add(a1);
				a2 = w2.mul(va).add(a2);
				a3 = w3.mul(va).add(a3);
				c0 = w0.mul(vb).add(c0);
				c1 = w1.mul(vb).add(c1);
				c2 = w2.mul(vb).add(c2);
				c3 = w3.mul(vb).add(c3);
			}
		}
		FloatVector.zero(F).add(a0).intoArray(out, 0);
		FloatVector.zero(F).add(a1).intoArray(out, L);
		FloatVector.zero(F).add(a2).intoArray(out, 2 * L);
		FloatVector.zero(F).add(a3).intoArray(out, 3 * L);
		FloatVector.zero(F).add(c0).intoArray(out, 4 * L);
		FloatVector.zero(F).add(c1).intoArray(out, 5 * L);
		FloatVector.zero(F).add(c2).intoArray(out, 6 * L);
		FloatVector.zero(F).add(c3).intoArray(out, 7 * L);
		// sum k lands in out[k], inside lane group k / L, which is already summed (L >= 2, so k / L < k for k >= 1)
		for (int k = 0; k < 8; k++) {
			float s = 0f;
			for (int l = 0; l < L; l++)
				s += out[k * L + l];
			float[] xr = k < 4 ? xa : xb;
			int ow = switch (k & 3) {
			case 0 -> o0;
			case 1 -> o1;
			case 2 -> o2;
			default -> o3;
			};
			for (int i = vend; i < cols; i++)
				s += w[ow + i] * xr[i];
			out[k] = s;
		}
	}
}
