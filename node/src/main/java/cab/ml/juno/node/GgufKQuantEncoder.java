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
 * Encodes floats into GGUF's 256-weight formats Q2_K, Q3_K, Q4_K, Q5_K and Q6_K for {@code ./juno quantize}, with
 * each sub-block's scale searched for the least error: the layouts {@link GgufReader} and {@link GgufKQuantCodec}
 * decode. {@link GgufKQuantCodec}'s own min/max encoder stays the one merge uses.
 *
 * <p>Per superblock: (1) each sub-block's scale (and minimum, for Q2_K, Q4_K, Q5_K) is searched; (2) those are
 * quantized against the superblock's FP16 scale (and FP16 minimum scale): 6 bits for Q3_K, Q4_K, Q5_K, 8 bits for
 * Q6_K, 4 bits for Q2_K; (3) every weight is rounded to the nearest level of the scales as stored, so the decoder
 * reconstructs the levels chosen here.
 * <ul>
 * <li>Formats with a minimum ({@link #searchWithMinimum}): levels {@code 0..nmax} over {@code [min, max]} (min at most
 * 0), then trial scales {@code (nmax + rmin + rdelta * i) / (max - min)}; for each trial the scale and minimum that
 * minimize the weighted squared (Q2_K: absolute) error of its levels in closed form; the best kept. Weights: Q4_K and
 * Q5_K {@code rms + |x|} over the sub-block, Q2_K {@code |x|}.</li>
 * <li>Q6_K ({@link #searchSymmetric}): levels {@code -nmax..nmax-1}, the value of largest magnitude on {@code -nmax},
 * 18 trial scales around it, the least-squares scale per trial weighted by {@code x^2}, the best kept.</li>
 * <li>Q3_K ({@link #searchQ3}): the same start, then up to five passes moving single levels while the weighted fit
 * improves.</li>
 * </ul>
 * An all-zero superblock encodes to zeros. Every byte of a block is written, so an output buffer may be reused.
 */
final class GgufKQuantEncoder {

	static final int QK = 256;

	/** Below this largest magnitude a sub-block is zero. */
	private static final float EPS = 1e-15f;

	private GgufKQuantEncoder() {
	}

	/** One superblock's working arrays, allocated once per {@link #encode} call. */
	private static final class Scratch {
		final int[] levels = new int[QK];
		final int[] trial = new int[32];
		final float[] weights = new float[32];
		final float[] scales = new float[16];
		final float[] mins = new float[16];
		final int[] scaleLevels = new int[16];
		final int[] minLevels = new int[16];
		/** The minimum {@link #searchWithMinimum} found, as a positive offset: {@code w = scale * l - min}. */
		float min;
	}

	/** Encodes {@code x[0, n)} ({@code n} a multiple of 256) into {@code out} from {@code off}. */
	static void encode(GgufQuantTarget format, float[] x, int n, byte[] out, int off) {
		if (n % QK != 0)
			throw new IllegalArgumentException(format + " needs a multiple of " + QK + " weights, got " + n);
		Scratch s = new Scratch();
		for (int b = 0, o = off; b < n; b += QK, o += format.blockBytes) {
			switch (format) {
			case Q2_K -> q2K(x, b, out, o, s);
			case Q3_K -> q3K(x, b, out, o, s);
			case Q4_K -> q4K5K(x, b, 15, out, o, s);
			case Q5_K -> q4K5K(x, b, 31, out, o, s);
			case Q6_K -> q6K(x, b, out, o, s);
			default -> throw new IllegalArgumentException(format + " is not a 256-weight format");
			}
		}
	}

	/** {@code [scales 16][qs 64][d][dmin]}: 16 sub-blocks of 16, 4-bit scale and minimum, 2-bit levels. */
	private static void q2K(float[] x, int b, byte[] out, int o, Scratch s) {
		float maxScale = 0f;
		float maxMin = 0f;
		for (int j = 0; j < 16; j++) {
			for (int l = 0; l < 16; l++)
				s.weights[l] = Math.abs(x[b + 16 * j + l]);
			s.scales[j] = searchWithMinimum(x, b + 16 * j, 16, 3, s.weights, s.levels, 16 * j, -0.5f, 0.1f, 15, true, s);
			s.mins[j] = s.min;
			maxScale = Math.max(maxScale, s.scales[j]);
			maxMin = Math.max(maxMin, s.mins[j]);
		}
		short dh = quantizeScales(s.scales, 16, maxScale, 15, s.scaleLevels);
		short mh = quantizeScales(s.mins, 16, maxMin, 15, s.minLevels);
		float d = Float.float16ToFloat(dh);
		float dmin = Float.float16ToFloat(mh);
		for (int j = 0; j < 16; j++) {
			out[o + j] = (byte) (s.scaleLevels[j] | s.minLevels[j] << 4);
			float dd = d * s.scaleLevels[j];
			if (dd == 0f)
				continue;
			float dm = dmin * s.minLevels[j];
			for (int l = 0; l < 16; l++)
				s.levels[16 * j + l] = clamp(Math.round((x[b + 16 * j + l] + dm) / dd), 0, 3);
		}
		int[] q = s.levels;
		for (int j = 0; j < QK; j += 128)
			for (int l = 0; l < 32; l++)
				out[o + 16 + j / 4 + l] = (byte) (q[j + l] | q[j + l + 32] << 2 | q[j + l + 64] << 4 | q[j + l + 96] << 6);
		GgufLegacyQuantEncoder.putLe16(out, o + 80, dh);
		GgufLegacyQuantEncoder.putLe16(out, o + 82, mh);
	}

	/**
	 * {@code [hmask 32][qs 64][scales 12][d]}: 16 sub-blocks of 16, 6-bit signed scales (stored plus 32), 3-bit signed
	 * levels (the third bit in {@code hmask}).
	 */
	private static void q3K(float[] x, int b, byte[] out, int o, Scratch s) {
		java.util.Arrays.fill(out, o, o + GgufQuantTarget.Q3_K.blockBytes, (byte) 0);
		float maxScale = 0f;
		float amax = 0f;
		for (int j = 0; j < 16; j++) {
			s.scales[j] = searchQ3(x, b + 16 * j, s.levels, 16 * j);
			if (Math.abs(s.scales[j]) > amax) {
				amax = Math.abs(s.scales[j]);
				maxScale = s.scales[j];
			}
		}
		if (amax < EPS)
			return;
		float iscale = -32f / maxScale;
		short dh = Float.floatToFloat16(1f / iscale);
		float d = Float.float16ToFloat(dh);
		int sc = o + 96;
		for (int j = 0; j < 16; j++) {
			int l = clamp(Math.round(iscale * s.scales[j]), -32, 31) + 32;
			s.scaleLevels[j] = l;
			if (j < 8)
				out[sc + j] = (byte) (l & 0xF);
			else
				out[sc + j - 8] |= (byte) ((l & 0xF) << 4);
			out[sc + 8 + j % 4] |= (byte) ((l >>> 4) << (2 * (j / 4)));
		}
		for (int j = 0; j < 16; j++) {
			float dd = d * (s.scaleLevels[j] - 32);
			if (dd == 0f)
				continue;
			for (int l = 0; l < 16; l++)
				s.levels[16 * j + l] = clamp(Math.round(x[b + 16 * j + l] / dd), -4, 3) + 4;
		}
		int[] q = s.levels;
		for (int j = 0, m = 0, hm = 1; j < QK; j++) {
			if (q[j] > 3) {
				out[o + m] |= (byte) hm;
				q[j] -= 4;
			}
			if (++m == 32) {
				m = 0;
				hm <<= 1;
			}
		}
		for (int j = 0; j < QK; j += 128)
			for (int l = 0; l < 32; l++)
				out[o + 32 + j / 4 + l] = (byte) (q[j + l] | q[j + l + 32] << 2 | q[j + l + 64] << 4 | q[j + l + 96] << 6);
		GgufLegacyQuantEncoder.putLe16(out, o + 108, dh);
	}

	/**
	 * Q4_K ({@code nmax} 15: {@code [d][dmin][scales 12][qs 128]}) or Q5_K ({@code nmax} 31:
	 * {@code [d][dmin][scales 12][qh 32][qs 128]}): 8 sub-blocks of 32, 6-bit scale and minimum.
	 */
	private static void q4K5K(float[] x, int b, int nmax, byte[] out, int o, Scratch s) {
		float maxScale = 0f;
		float maxMin = 0f;
		for (int j = 0; j < 8; j++) {
			int so = b + 32 * j;
			float sumX2 = 0f;
			for (int l = 0; l < 32; l++)
				sumX2 += x[so + l] * x[so + l];
			float rms = (float) Math.sqrt(sumX2 / 32);
			for (int l = 0; l < 32; l++)
				s.weights[l] = rms + Math.abs(x[so + l]);
			s.scales[j] = nmax == 15
					? searchWithMinimum(x, so, 32, 15, s.weights, s.levels, 32 * j, -1f, 0.1f, 20, false, s)
					: searchWithMinimum(x, so, 32, 31, s.weights, s.levels, 32 * j, -0.5f, 0.1f, 15, false, s);
			s.mins[j] = s.min;
			maxScale = Math.max(maxScale, s.scales[j]);
			maxMin = Math.max(maxMin, s.mins[j]);
		}
		short dh = quantizeScales(s.scales, 8, maxScale, 63, s.scaleLevels);
		short mh = quantizeScales(s.mins, 8, maxMin, 63, s.minLevels);
		int[] ls = s.scaleLevels;
		int[] lm = s.minLevels;
		GgufLegacyQuantEncoder.putLe16(out, o, dh);
		GgufLegacyQuantEncoder.putLe16(out, o + 2, mh);
		for (int j = 0; j < 4; j++) {
			out[o + 4 + j] = (byte) (ls[j] | (ls[j + 4] >>> 4) << 6);
			out[o + 8 + j] = (byte) (lm[j] | (lm[j + 4] >>> 4) << 6);
			out[o + 12 + j] = (byte) ((ls[j + 4] & 0xF) | (lm[j + 4] & 0xF) << 4);
		}
		float d = Float.float16ToFloat(dh);
		float dmin = Float.float16ToFloat(mh);
		for (int j = 0; j < 8; j++) {
			float dd = d * ls[j];
			if (dd == 0f)
				continue;
			float dm = dmin * lm[j];
			for (int l = 0; l < 32; l++)
				s.levels[32 * j + l] = clamp(Math.round((x[b + 32 * j + l] + dm) / dd), 0, nmax);
		}
		int[] q = s.levels;
		if (nmax == 15) {
			for (int j = 0; j < QK; j += 64)
				for (int l = 0; l < 32; l++)
					out[o + 16 + j / 2 + l] = (byte) (q[j + l] | q[j + l + 32] << 4);
			return;
		}
		java.util.Arrays.fill(out, o + 16, o + 48, (byte) 0);
		for (int j = 0, m1 = 1, m2 = 2; j < QK; j += 64, m1 <<= 2, m2 <<= 2)
			for (int l = 0; l < 32; l++) {
				int l1 = q[j + l];
				int l2 = q[j + l + 32];
				if (l1 > 15) {
					l1 -= 16;
					out[o + 16 + l] |= (byte) m1;
				}
				if (l2 > 15) {
					l2 -= 16;
					out[o + 16 + l] |= (byte) m2;
				}
				out[o + 48 + j / 2 + l] = (byte) (l1 | l2 << 4);
			}
	}

	/** {@code [ql 128][qh 64][scales 16][d]}: 16 sub-blocks of 16, 8-bit signed scales, 6-bit signed levels. */
	private static void q6K(float[] x, int b, byte[] out, int o, Scratch s) {
		float maxScale = 0f;
		float amax = 0f;
		for (int j = 0; j < 16; j++) {
			s.scales[j] = searchSymmetric(x, b + 16 * j, 16, 32, s.levels, 16 * j);
			if (Math.abs(s.scales[j]) > amax) {
				amax = Math.abs(s.scales[j]);
				maxScale = s.scales[j];
			}
		}
		if (amax < EPS) {
			java.util.Arrays.fill(out, o, o + GgufQuantTarget.Q6_K.blockBytes, (byte) 0);
			return;
		}
		float iscale = -128f / maxScale;
		short dh = Float.floatToFloat16(1f / iscale);
		float d = Float.float16ToFloat(dh);
		for (int j = 0; j < 16; j++) {
			int sc = Math.min(127, Math.round(iscale * s.scales[j]));
			out[o + 192 + j] = (byte) sc;
			float dd = d * sc;
			if (dd == 0f)
				continue;
			for (int l = 0; l < 16; l++)
				s.levels[16 * j + l] = clamp(Math.round(x[b + 16 * j + l] / dd), -32, 31) + 32;
		}
		int[] q = s.levels;
		for (int j = 0; j < QK; j += 128) {
			int ql = o + j / 2;
			int qh = o + 128 + j / 4;
			for (int l = 0; l < 32; l++) {
				int q1 = q[j + l];
				int q2 = q[j + l + 32];
				int q3 = q[j + l + 64];
				int q4 = q[j + l + 96];
				out[ql + l] = (byte) ((q1 & 0xF) | (q3 & 0xF) << 4);
				out[ql + l + 32] = (byte) ((q2 & 0xF) | (q4 & 0xF) << 4);
				out[qh + l] = (byte) (q1 >>> 4 | (q2 >>> 4) << 2 | (q3 >>> 4) << 4 | (q4 >>> 4) << 6);
			}
		}
		GgufLegacyQuantEncoder.putLe16(out, o + 208, dh);
	}

	/**
	 * Levels of {@code values[0, n)} against their largest, {@code levels}-level FP16 scale:
	 * {@code round(v * levels / max)} into {@code into}; returns the scale {@code max / levels} as FP16 (0 when
	 * {@code max} is not positive).
	 */
	private static short quantizeScales(float[] values, int n, float max, int levels, int[] into) {
		float inv = max > 0f ? levels / max : 0f;
		for (int j = 0; j < n; j++)
			into[j] = clamp(Math.round(inv * values[j]), 0, levels);
		return max > 0f ? Float.floatToFloat16(max / levels) : 0;
	}

	/**
	 * Scale and minimum for {@code x[o, o + n)} on levels {@code 0..nmax}, minimizing
	 * {@code sum w_i * err(scale * l_i + min - x_i)} with {@code err} squared, or absolute when {@code absolute}.
	 * Levels go to {@code levels[lo, lo + n)}; returns the scale, and leaves the minimum in {@code s.min} as a positive
	 * offset.
	 */
	private static float searchWithMinimum(float[] x, int o, int n, int nmax, float[] w, int[] levels, int lo,
			float rmin, float rdelta, int nstep, boolean absolute, Scratch s) {
		float min = x[o];
		float max = x[o];
		float sumW = w[0];
		float sumX = w[0] * x[o];
		for (int i = 1; i < n; i++) {
			float v = x[o + i];
			min = Math.min(min, v);
			max = Math.max(max, v);
			sumW += w[i];
			sumX += w[i] * v;
		}
		if (min > 0f)
			min = 0f;
		if (max == min) {
			java.util.Arrays.fill(levels, lo, lo + n, 0);
			s.min = -min;
			return 0f;
		}
		float iscale = nmax / (max - min);
		float scale = 1f / iscale;
		float best = 0f;
		for (int i = 0; i < n; i++) {
			int l = clamp(Math.round(iscale * (x[o + i] - min)), 0, nmax);
			levels[lo + i] = l;
			float diff = scale * l + min - x[o + i];
			best += w[i] * (absolute ? Math.abs(diff) : diff * diff);
		}
		int[] trial = s.trial;
		for (int step = 0; step <= nstep; step++) {
			iscale = (rmin + rdelta * step + nmax) / (max - min);
			float sumL = 0f;
			float sumL2 = 0f;
			float sumXL = 0f;
			for (int i = 0; i < n; i++) {
				int l = clamp(Math.round(iscale * (x[o + i] - min)), 0, nmax);
				trial[i] = l;
				sumL += w[i] * l;
				sumL2 += w[i] * l * l;
				sumXL += w[i] * l * x[o + i];
			}
			float det = sumW * sumL2 - sumL * sumL;
			if (det <= 0f)
				continue;
			float trialScale = (sumW * sumXL - sumX * sumL) / det;
			float trialMin = (sumL2 * sumX - sumL * sumXL) / det;
			if (trialMin > 0f) {
				trialMin = 0f;
				trialScale = sumXL / sumL2;
			}
			float err = 0f;
			for (int i = 0; i < n; i++) {
				float diff = trialScale * trial[i] + trialMin - x[o + i];
				err += w[i] * (absolute ? Math.abs(diff) : diff * diff);
			}
			if (err < best) {
				System.arraycopy(trial, 0, levels, lo, n);
				best = err;
				scale = trialScale;
				min = trialMin;
			}
		}
		s.min = -min;
		return scale;
	}

	/**
	 * Signed scale for {@code x[o, o + n)} on levels {@code -nmax..nmax-1}, weighted by {@code x^2}: the largest
	 * magnitude on {@code -nmax}, then 18 trial scales {@code -(nmax + 0.1 i) / max}, keeping the best least-squares
	 * fit. Levels plus {@code nmax} go to {@code levels[lo, lo + n)}.
	 */
	private static float searchSymmetric(float[] x, int o, int n, int nmax, int[] levels, int lo) {
		float max = largest(x, o, n);
		if (Math.abs(max) < EPS) {
			java.util.Arrays.fill(levels, lo, lo + n, 0);
			return 0f;
		}
		float iscale = -nmax / max;
		float sumLX = 0f;
		float sumL2 = 0f;
		for (int i = 0; i < n; i++) {
			float v = x[o + i];
			int l = clamp(Math.round(iscale * v), -nmax, nmax - 1);
			levels[lo + i] = l + nmax;
			sumLX += v * v * v * l;
			sumL2 += v * v * l * l;
		}
		float scale = sumL2 > 0f ? sumLX / sumL2 : 0f;
		float best = scale * sumLX;
		for (int step = -9; step <= 9; step++) {
			if (step == 0)
				continue;
			iscale = -(nmax + 0.1f * step) / max;
			sumLX = 0f;
			sumL2 = 0f;
			for (int i = 0; i < n; i++) {
				float v = x[o + i];
				int l = clamp(Math.round(iscale * v), -nmax, nmax - 1);
				sumLX += v * v * v * l;
				sumL2 += v * v * l * l;
			}
			if (sumL2 > 0f && sumLX * sumLX > best * sumL2) {
				for (int i = 0; i < n; i++)
					levels[lo + i] = nmax + clamp(Math.round(iscale * x[o + i]), -nmax, nmax - 1);
				scale = sumLX / sumL2;
				best = scale * sumLX;
			}
		}
		return scale;
	}

	/**
	 * Q3_K's signed scale for the 16 values at {@code x[o]} on levels {@code -4..3}, weighted by {@code x^2}: the
	 * largest magnitude on {@code -4}, then up to five passes that move one level at a time while the weighted fit
	 * {@code (sum w x l)^2 / sum w l^2} grows. Levels plus 4 go to {@code levels[lo, lo + 16)}.
	 */
	private static float searchQ3(float[] x, int o, int[] levels, int lo) {
		final int n = 16;
		final int nmax = 4;
		float max = largest(x, o, n);
		if (Math.abs(max) < EPS) {
			java.util.Arrays.fill(levels, lo, lo + n, 0);
			return 0f;
		}
		float iscale = -nmax / max;
		float sumLX = 0f;
		float sumL2 = 0f;
		for (int i = 0; i < n; i++) {
			float v = x[o + i];
			int l = clamp(Math.round(iscale * v), -nmax, nmax - 1);
			levels[lo + i] = l;
			sumLX += v * v * v * l;
			sumL2 += v * v * l * l;
		}
		for (int pass = 0; pass < 5; pass++) {
			int changed = 0;
			for (int i = 0; i < n; i++) {
				float v = x[o + i];
				float w = v * v;
				int cur = levels[lo + i];
				float slx = sumLX - w * v * cur;
				if (slx <= 0f)
					continue;
				float sl2 = sumL2 - w * cur * cur;
				int next = clamp(Math.round(v * sl2 / slx), -nmax, nmax - 1);
				if (next == cur)
					continue;
				slx += w * v * next;
				sl2 += w * next * next;
				if (sl2 > 0f && slx * slx * sumL2 > sumLX * sumLX * sl2) {
					levels[lo + i] = next;
					sumLX = slx;
					sumL2 = sl2;
					changed++;
				}
			}
			if (changed == 0)
				break;
		}
		for (int i = 0; i < n; i++)
			levels[lo + i] += nmax;
		return sumL2 > 0f ? sumLX / sumL2 : 0f;
	}

	/** The value of largest magnitude in {@code x[o, o + n)}, sign kept. */
	private static float largest(float[] x, int o, int n) {
		float max = 0f;
		float amax = 0f;
		for (int i = 0; i < n; i++) {
			float a = Math.abs(x[o + i]);
			if (a > amax) {
				amax = a;
				max = x[o + i];
			}
		}
		return max;
	}

	private static int clamp(int v, int lo, int hi) {
		return v < lo ? lo : v > hi ? hi : v;
	}
}
