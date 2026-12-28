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

import java.lang.foreign.MemorySegment;

/**
 * Weights in GGUF tensor type 30 (BF16): two little-endian bytes per weight, the upper half of the float they stand for, so
 * a decoded weight is exact and a product equals the F32 matrix's bit for bit. The bytes are little-endian whatever
 * {@code --byteOrder} says, which governs activations between nodes only.
 */
final class Bf16Weights {

	static final int TYPE = 30;

	private Bf16Weights() {
	}

	private static float weight(byte[] raw, int at) {
		return Float.intBitsToFloat((raw[at] & 0xFF) << 16 | raw[at + 1] << 24);
	}

	/** The first {@code n} weights. */
	static float[] decode(byte[] raw, int n) {
		float[] out = new float[n];
		for (int i = 0; i < n; i++)
			out[i] = weight(raw, i * 2);
		return out;
	}

	/** {@code y[r - rowStart] = A[r] * x} for the rows {@code [rowStart, rowEnd)}. */
	static float[] matVec(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		float[] y = new float[rowEnd - rowStart];
		CpuThreads.forEach(y.length, r -> {
			byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * cols * 2, cols * 2);
			float acc = 0f;
			for (int c = 0; c < cols; c++)
				acc += weight(raw, c * 2) * x[c];
			y[r] = acc;
		});
		return y;
	}
}
