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
 * Encodes floats into GGUF's 32-weight block formats Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1 for {@code ./juno quantize}:
 * the layouts {@link GgufLegacyQuantCodec} (and {@link GgufReader} for Q8_0) decode.
 *
 * <p>Each block's scale (and minimum) is stored as FP16 and every weight is rounded to the nearest level of the
 * <em>stored</em> values, so the decoder reconstructs exactly the levels chosen here. Q8_0 scales by the largest
 * magnitude ({@code d = amax / 127}); Q4_0 and Q5_0 by the signed value of largest magnitude, mapped to the most
 * negative level ({@code d = max / -8}, {@code max / -16}), so that value is exact and the opposite end may clip by one
 * level; Q4_1 and Q5_1 span minimum to maximum ({@code d = (max - min) / 15}, {@code / 31}, {@code m = min}). An
 * all-zero block encodes to zeros.
 *
 * <p>Stateless; every method writes only the bytes it is given.
 */
final class GgufLegacyQuantEncoder {

	static final int BLOCK = 32;

	private GgufLegacyQuantEncoder() {
	}

	/** Encodes {@code x[0, n)} ({@code n} a multiple of 32) into {@code out} from {@code off}. */
	static void encode(GgufQuantTarget format, float[] x, int n, byte[] out, int off) {
		if (n % BLOCK != 0)
			throw new IllegalArgumentException(format + " needs a multiple of " + BLOCK + " weights, got " + n);
		int[] q = new int[BLOCK];
		for (int b = 0, o = off; b < n; b += BLOCK, o += format.blockBytes) {
			switch (format) {
			case Q8_0 -> q8_0(x, b, out, o);
			case Q4_0 -> symmetric(x, b, 8, q, out, o, false);
			case Q5_0 -> symmetric(x, b, 16, q, out, o, true);
			case Q4_1 -> withMinimum(x, b, 15, q, out, o, false);
			case Q5_1 -> withMinimum(x, b, 31, q, out, o, true);
			default -> throw new IllegalArgumentException(format + " is not a 32-weight block format");
			}
		}
	}

	/** {@code [d][32 x int8]}. */
	private static void q8_0(float[] x, int b, byte[] out, int o) {
		float amax = 0f;
		for (int i = 0; i < BLOCK; i++)
			amax = Math.max(amax, Math.abs(x[b + i]));
		short dh = Float.floatToFloat16(amax / 127f);
		float d = Float.float16ToFloat(dh);
		float id = d != 0f ? 1f / d : 0f;
		putLe16(out, o, dh);
		for (int i = 0; i < BLOCK; i++)
			out[o + 2 + i] = (byte) clamp(Math.round(x[b + i] * id), -127, 127);
	}

	/**
	 * Q4_0 ({@code half} 8: {@code [d][qs]}) or Q5_0 ({@code half} 16: {@code [d][qh][qs]}): {@code w = (q - half) * d},
	 * {@code q} in {@code [0, 2 * half)}.
	 */
	private static void symmetric(float[] x, int b, int half, int[] q, byte[] out, int o, boolean fifthBit) {
		float max = 0f;
		float amax = 0f;
		for (int i = 0; i < BLOCK; i++) {
			float v = x[b + i];
			if (Math.abs(v) > amax) {
				amax = Math.abs(v);
				max = v;
			}
		}
		short dh = Float.floatToFloat16(max / -half);
		float d = Float.float16ToFloat(dh);
		float id = d != 0f ? 1f / d : 0f;
		for (int i = 0; i < BLOCK; i++)
			q[i] = clamp(Math.round(x[b + i] * id) + half, 0, 2 * half - 1);
		putLe16(out, o, dh);
		pack(q, out, o + 2, fifthBit);
	}

	/**
	 * Q4_1 ({@code levels} 15: {@code [d][m][qs]}) or Q5_1 ({@code levels} 31: {@code [d][m][qh][qs]}):
	 * {@code w = q * d + m}, {@code q} in {@code [0, levels]}.
	 */
	private static void withMinimum(float[] x, int b, int levels, int[] q, byte[] out, int o, boolean fifthBit) {
		float min = Float.POSITIVE_INFINITY;
		float max = Float.NEGATIVE_INFINITY;
		for (int i = 0; i < BLOCK; i++) {
			min = Math.min(min, x[b + i]);
			max = Math.max(max, x[b + i]);
		}
		short dh = Float.floatToFloat16((max - min) / levels);
		short mh = Float.floatToFloat16(min);
		float d = Float.float16ToFloat(dh);
		float m = Float.float16ToFloat(mh);
		float id = d != 0f ? 1f / d : 0f;
		for (int i = 0; i < BLOCK; i++)
			q[i] = clamp(Math.round((x[b + i] - m) * id), 0, levels);
		putLe16(out, o, dh);
		putLe16(out, o + 2, mh);
		pack(q, out, o + 4, fifthBit);
	}

	/**
	 * Nibbles (weight {@code j} low, {@code j + 16} high in byte {@code j}), after the fifth bits as one little-endian
	 * {@code uint32} (bit {@code j} for weight {@code j}) when there are any.
	 */
	private static void pack(int[] q, byte[] out, int p, boolean fifthBit) {
		if (fifthBit) {
			int qh = 0;
			for (int j = 0; j < BLOCK; j++)
				qh |= ((q[j] >>> 4) & 1) << j;
			out[p] = (byte) qh;
			out[p + 1] = (byte) (qh >>> 8);
			out[p + 2] = (byte) (qh >>> 16);
			out[p + 3] = (byte) (qh >>> 24);
			p += 4;
		}
		for (int j = 0; j < 16; j++)
			out[p + j] = (byte) ((q[j] & 0xF) | (q[j + 16] & 0xF) << 4);
	}

	static void putLe16(byte[] out, int o, short v) {
		out[o] = (byte) v;
		out[o + 1] = (byte) (v >>> 8);
	}

	static int clamp(int v, int lo, int hi) {
		return v < lo ? lo : v > hi ? hi : v;
	}
}
