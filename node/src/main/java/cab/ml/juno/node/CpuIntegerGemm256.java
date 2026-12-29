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
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The tile and weight unpack of {@link CpuIntegerGemm} at 256-bit lanes, for
 * hosts with 256-bit integer instructions; chosen by {@link CpuIntegerWidth}.
 * The call structure, activations, scratch and task split are
 * {@link CpuIntegerGemm}'s.
 *
 * <p>The unpack extracts 32 packed bytes per vector where the 128-bit form takes
 * 16, and writes the same 16-bit weights and factors. {@link #pair} then reorders
 * weights and activations alike, so that a vector holds eight values of one
 * sub-block and eight of another. The tile adds as many products per lane before
 * widening as the 128-bit form does (four for Q4_K and Q5_K, two for Q6_K and
 * Q8_0) and widens and scales two sub-blocks at once: half the widenings per
 * weight. A sixteen-lane vector of one sub-block would widen as often as the
 * 128-bit form, on vectors twice as wide, which a core with 128-bit execution
 * units runs slower than the 128-bit tile. Against that tile only float rounding
 * changes. Each pass takes two activation rows, not four, and the offset term
 * is a method of its own: C2 stops inlining lane operations past a node count
 * per method, and the ones it leaves out, the last of the method, allocate on
 * every call. No vector crosses a call, and a vector carried around a loop is
 * only ever an argument.
 */
final class CpuIntegerGemm256 {

	private static final VectorSpecies<Byte> BY = ByteVector.SPECIES_256;
	private static final VectorSpecies<Short> S = ShortVector.SPECIES_256;
	private static final VectorSpecies<Float> F = FloatVector.SPECIES_256;

	private CpuIntegerGemm256() {
	}

	/**
	 * Reorders {@code n} 16-bit values (a multiple of 64) in place so that each sixteen-lane vector holds eight values
	 * of the first 32 of its 64 in the low half and the eight 32 places on in the high half. Weights and activations
	 * take the same order, so every product is unchanged. Plain 64-bit moves: as Vector API loads and stores this
	 * boxed its vectors in some JVMs, on every call.
	 */
	static void pair(MemorySegment a, int from, int n) {
		for (long o = 2L * from, end = 2L * (from + n); o < end; o += 128) {
			long a1 = a.get(WeightBytes.LE64, o + 16), b1 = a.get(WeightBytes.LE64, o + 24);
			long a2 = a.get(WeightBytes.LE64, o + 32), b2 = a.get(WeightBytes.LE64, o + 40);
			long a3 = a.get(WeightBytes.LE64, o + 48), b3 = a.get(WeightBytes.LE64, o + 56);
			long a4 = a.get(WeightBytes.LE64, o + 64), b4 = a.get(WeightBytes.LE64, o + 72);
			long a5 = a.get(WeightBytes.LE64, o + 80), b5 = a.get(WeightBytes.LE64, o + 88);
			long a6 = a.get(WeightBytes.LE64, o + 96), b6 = a.get(WeightBytes.LE64, o + 104);
			a.set(WeightBytes.LE64, o + 16, a4);
			a.set(WeightBytes.LE64, o + 24, b4);
			a.set(WeightBytes.LE64, o + 32, a1);
			a.set(WeightBytes.LE64, o + 40, b1);
			a.set(WeightBytes.LE64, o + 48, a5);
			a.set(WeightBytes.LE64, o + 56, b5);
			a.set(WeightBytes.LE64, o + 64, a2);
			a.set(WeightBytes.LE64, o + 72, b2);
			a.set(WeightBytes.LE64, o + 80, a6);
			a.set(WeightBytes.LE64, o + 88, b6);
			a.set(WeightBytes.LE64, o + 96, a3);
			a.set(WeightBytes.LE64, o + 104, b3);
		}
	}

	/** One activation row put in {@link #pair}'s order, with its scales in that order, four times each. */
	static void pairActivations(MemorySegment q, float[] d, float[] pairD, int from, int cols) {
		pair(q, from, cols);
		for (int i = 0; i < cols >> 3; i++)
			pairD[(from >> 3) + i] = d[(from >> 5) + (i >> 2)];
	}

	/** One row's sub-block scales in {@link #pair}'s order, four times each: one float per int lane of the tile. */
	private static void pairScales(float[] sc, int so, boolean sub16, float[] ps, int po) {
		if (sub16)
			for (int g = 0; g < 8; g++) {
				int j = (g >> 1) * 4 + (g & 1);
				for (int l = 0; l < 4; l++) {
					ps[po + g * 8 + l] = sc[so + j];
					ps[po + g * 8 + 4 + l] = sc[so + j + 2];
				}
			}
		else
			for (int i = 0; i < 32; i++)
				ps[po + i] = sc[so + (i >> 2)];
	}

	static void tile(CpuIntegerGemm.TileScratch ts, int type, MemorySegment raw, CpuIntegerGemm.Activations act, int batch,
			int cols, int r0, int r1, float[][] Y, int rowStart) {
		int nr = r1 - r0;
		int pb = act.padded;
		if (ts.acc.length < CpuIntegerGemm.TILE_ROWS * pb)
			ts.acc = new float[CpuIntegerGemm.TILE_ROWS * pb];
		float[] acc = ts.acc;
		java.util.Arrays.fill(acc, 0, nr * pb, 0f);
		int blocks = cols / 256;
		boolean sub16 = type == 14 || type == 8;
		float[] xds = sub16 ? act.dsum16 : act.dsum32;
		short[] xq = act.q;
		float[] pd = act.pairD;
		short[] w = ts.w;
		float[] sc = ts.scale;
		float[] ps = ts.pairScale;
		float[] off = ts.offset;
		float[] ot = ts.offsetTerms;
		float[] lanes = ts.lanes;
		for (int kb = 0; kb < blocks; kb++) {
			for (int r = 0; r < nr; r++) {
				unpack(type, raw, r0 + r, kb, cols, w, r * 256, sc, off, r * 16);
				pairScales(sc, r * 16, sub16, ps, r * 64);
			}
			pair(ts.wBytes, 0, nr * 256);
			if (sub16)
				for (int b = 0; b < pb; b += 2) {
					offsetTerms16(off, xds, ot, nr, (b * cols + kb * 256) >> 4, cols >> 4);
					twoRows16(w, ps, ot, xq, pd, acc, nr, pb, b, b * cols + kb * 256, cols, lanes);
				}
			else
				for (int b = 0; b < pb; b += 2) {
					offsetTerms32(off, xds, ot, nr, (b * cols + kb * 256) >> 5, cols >> 5);
					twoRows32(w, ps, ot, xq, pd, acc, nr, pb, b, b * cols + kb * 256, cols, lanes);
				}
		}
		for (int r = 0; r < nr; r++) {
			int yr = r0 + r - rowStart;
			for (int b = 0; b < batch; b++)
				Y[b][yr] = acc[r * pb + b];
		}
	}

	/**
	 * The offset term of two activation rows (their sums {@code rowStride} apart from {@code xs}) against every weight
	 * row: eight lanes per output, which the two-row form adds to its sums. Apart from it, because C2 stops inlining
	 * lane operations past a node count per method, and the ones it leaves out allocate.
	 */
	private static void offsetTerms32(float[] off, float[] xds, float[] ot, int nr, int xs, int rowStride) {
		for (int r = 0; r < nr; r++) {
			FloatVector o = FloatVector.fromArray(F, off, r * 16).neg();
			for (int n = 0; n < 2; n++)
				o.mul(FloatVector.fromArray(F, xds, xs + n * rowStride)).intoArray(ot, r * 16 + n * 8);
		}
	}

	/** {@link #offsetTerms32} for the formats of sixteen sub-blocks per block. */
	private static void offsetTerms16(float[] off, float[] xds, float[] ot, int nr, int xs, int rowStride) {
		for (int r = 0; r < nr; r++) {
			FloatVector o0 = FloatVector.fromArray(F, off, r * 16).neg();
			FloatVector o8 = FloatVector.fromArray(F, off, r * 16 + 8).neg();
			for (int n = 0; n < 2; n++)
				o0.mul(FloatVector.fromArray(F, xds, xs + n * rowStride))
						.add(o8.mul(FloatVector.fromArray(F, xds, xs + n * rowStride + 8))).intoArray(ot, r * 16 + n * 8);
		}
	}

	/**
	 * Activation rows {@code b} and {@code b + 1} against every row of the unpacked block, 16-weight sub-blocks: each vector holds eight weights of two
	 * sub-blocks, so one widening and one scaling serve 32 weights.
	 */
	private static void twoRows16(short[] w, float[] ps, float[] ot, short[] xq, float[] pd,
			float[] acc, int nr, int batch, int b, int xo0, int cols, float[] lanes) {
		int xo1 = xo0 + 1 * cols;
		int xp0 = xo0 >> 3;
		int xp1 = xo1 >> 3;
		for (int r = 0; r < nr; r++) {
			int wo = r * 256;
			int to = r * 16;
			int po = r * 64;
			FloatVector f0 = FloatVector.zero(F);
			FloatVector f1 = FloatVector.zero(F);
			for (int g = 0; g < 8; g++) {
				int e = g * 32;
				int p = (g >> 1) * 8;
				ShortVector w0 = ShortVector.fromArray(S, w, wo + e + 0);
				ShortVector w16 = ShortVector.fromArray(S, w, wo + e + 16);
				FloatVector s = FloatVector.fromArray(F, ps, po + g * 8);
				IntVector v0 = w0.mul(ShortVector.fromArray(S, xq, xo0 + e))
						.add(w16.mul(ShortVector.fromArray(S, xq, xo0 + e + 16))).reinterpretAsInts();
				f0 = ((FloatVector) v0.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16)
						.add(v0.lanewise(VectorOperators.ASHR, 16)).convertShape(VectorOperators.I2F, F, 0))
						.mul(s.mul(FloatVector.fromArray(F, pd, xp0 + p))).add(f0);
				IntVector v1 = w0.mul(ShortVector.fromArray(S, xq, xo1 + e))
						.add(w16.mul(ShortVector.fromArray(S, xq, xo1 + e + 16))).reinterpretAsInts();
				f1 = ((FloatVector) v1.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16)
						.add(v1.lanewise(VectorOperators.ASHR, 16)).convertShape(VectorOperators.I2F, F, 0))
						.mul(s.mul(FloatVector.fromArray(F, pd, xp1 + p))).add(f1);
			}
			FloatVector.fromArray(F, ot, to + 0).add(f0).intoArray(lanes, 0);
			FloatVector.fromArray(F, ot, to + 8).add(f1).intoArray(lanes, 8);
			acc[r * batch + b + 0] += ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
					+ ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
			acc[r * batch + b + 1] += ((lanes[8] + lanes[9]) + (lanes[10] + lanes[11]))
					+ ((lanes[12] + lanes[13]) + (lanes[14] + lanes[15]));
		}
	}

	/** The same for 32-weight sub-blocks: one widening and one scaling serve 64 weights. */
	private static void twoRows32(short[] w, float[] ps, float[] ot, short[] xq, float[] pd,
			float[] acc, int nr, int batch, int b, int xo0, int cols, float[] lanes) {
		int xo1 = xo0 + 1 * cols;
		int xp0 = xo0 >> 3;
		int xp1 = xo1 >> 3;
		for (int r = 0; r < nr; r++) {
			int wo = r * 256;
			int to = r * 16;
			int po = r * 64;
			FloatVector f0 = FloatVector.zero(F);
			FloatVector f1 = FloatVector.zero(F);
			for (int g = 0; g < 4; g++) {
				int e = g * 64;
				int p = g * 8;
				ShortVector w0 = ShortVector.fromArray(S, w, wo + e + 0);
				ShortVector w16 = ShortVector.fromArray(S, w, wo + e + 16);
				ShortVector w32 = ShortVector.fromArray(S, w, wo + e + 32);
				ShortVector w48 = ShortVector.fromArray(S, w, wo + e + 48);
				FloatVector s = FloatVector.fromArray(F, ps, po + p);
				IntVector v0 = w0.mul(ShortVector.fromArray(S, xq, xo0 + e))
						.add(w16.mul(ShortVector.fromArray(S, xq, xo0 + e + 16)))
						.add(w32.mul(ShortVector.fromArray(S, xq, xo0 + e + 32)))
						.add(w48.mul(ShortVector.fromArray(S, xq, xo0 + e + 48))).reinterpretAsInts();
				f0 = ((FloatVector) v0.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16)
						.add(v0.lanewise(VectorOperators.ASHR, 16)).convertShape(VectorOperators.I2F, F, 0))
						.mul(s.mul(FloatVector.fromArray(F, pd, xp0 + p))).add(f0);
				IntVector v1 = w0.mul(ShortVector.fromArray(S, xq, xo1 + e))
						.add(w16.mul(ShortVector.fromArray(S, xq, xo1 + e + 16)))
						.add(w32.mul(ShortVector.fromArray(S, xq, xo1 + e + 32)))
						.add(w48.mul(ShortVector.fromArray(S, xq, xo1 + e + 48))).reinterpretAsInts();
				f1 = ((FloatVector) v1.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16)
						.add(v1.lanewise(VectorOperators.ASHR, 16)).convertShape(VectorOperators.I2F, F, 0))
						.mul(s.mul(FloatVector.fromArray(F, pd, xp1 + p))).add(f1);
			}
			FloatVector.fromArray(F, ot, to + 0).add(f0).intoArray(lanes, 0);
			FloatVector.fromArray(F, ot, to + 8).add(f1).intoArray(lanes, 8);
			acc[r * batch + b + 0] += ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
					+ ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
			acc[r * batch + b + 1] += ((lanes[8] + lanes[9]) + (lanes[10] + lanes[11]))
					+ ((lanes[12] + lanes[13]) + (lanes[14] + lanes[15]));
		}
	}

	private static float f16(MemorySegment raw, int off) {
		return GgufReader.f16ToF32(WeightBytes.le16(raw, off));
	}

	/**
	 * {@link CpuIntegerGemm#unpack} with 32 packed bytes per vector; the same weights and factors, and the same one
	 * method per format.
	 */
	static void unpack(int type, MemorySegment raw, int row, int kb, int cols, short[] w, int wo, float[] sc,
			float[] off, int so) {
		switch (type) {
		case 12 -> unpackQ4K(raw, row, kb, cols, w, wo, sc, off, so);
		case 13 -> unpackQ5K(raw, row, kb, cols, w, wo, sc, off, so);
		case 14 -> unpackQ6K(raw, row, kb, cols, w, wo, sc, off, so);
		case 8 -> unpackQ8_0(raw, row, kb, cols, w, wo, sc, off, so);
		default -> throw new IllegalArgumentException("type " + type);
		}
	}

	/** {@link #unpack} for Q4_K. */
	private static void unpackQ4K(MemorySegment raw, int row, int kb, int cols, short[] w, int wo, float[] sc,
			float[] off, int so) {
		int bo = (row * (cols / 256) + kb) * 144;
		long h0 = raw.get(WeightBytes.LE64, bo);
		long h1 = raw.get(WeightBytes.LE64, bo + 8);
		long scales = WeightBytes.q4kScales(h0, h1);
		long mins = WeightBytes.q4kMins(h0, h1);
		float d = GgufReader.f16ToF32((short) h0);
		float dmin = GgufReader.f16ToF32((short) (h0 >>> 16));
		for (int g = 0; g < 4; g++) {
			int e = wo + g * 64;
			ByteVector v = ByteVector.fromMemorySegment(BY, raw, bo + 16 + g * 32, java.nio.ByteOrder.LITTLE_ENDIAN);
			ByteVector lo = v.and((byte) 0x0F);
			ByteVector hi = v.lanewise(VectorOperators.LSHR, 4);
			((ShortVector) lo.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e);
			((ShortVector) lo.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 16);
			((ShortVector) hi.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e + 32);
			((ShortVector) hi.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 48);
			sc[so + 2 * g] = d * (float) WeightBytes.ubyte(scales, 2 * g);
			sc[so + 2 * g + 1] = d * (float) WeightBytes.ubyte(scales, 2 * g + 1);
			off[so + 2 * g] = dmin * (float) WeightBytes.ubyte(mins, 2 * g);
			off[so + 2 * g + 1] = dmin * (float) WeightBytes.ubyte(mins, 2 * g + 1);
		}
	}

	/** {@link #unpack} for Q5_K. */
	private static void unpackQ5K(MemorySegment raw, int row, int kb, int cols, short[] w, int wo, float[] sc,
			float[] off, int so) {
		int bo = (row * (cols / 256) + kb) * 176;
		long h0 = raw.get(WeightBytes.LE64, bo);
		long h1 = raw.get(WeightBytes.LE64, bo + 8);
		long scales = WeightBytes.q4kScales(h0, h1);
		long mins = WeightBytes.q4kMins(h0, h1);
		float d = GgufReader.f16ToF32((short) h0);
		float dmin = GgufReader.f16ToF32((short) (h0 >>> 16));
		ByteVector h = ByteVector.fromMemorySegment(BY, raw, bo + 16, java.nio.ByteOrder.LITTLE_ENDIAN);
		for (int g = 0; g < 4; g++) {
			int e = wo + g * 64;
			ByteVector v = ByteVector.fromMemorySegment(BY, raw, bo + 48 + g * 32, java.nio.ByteOrder.LITTLE_ENDIAN);
			ByteVector lo = v.and((byte) 0x0F)
					.or(h.lanewise(VectorOperators.LSHR, 2 * g).and((byte) 1).lanewise(VectorOperators.LSHL, 4));
			ByteVector hi = v.lanewise(VectorOperators.LSHR, 4)
					.or(h.lanewise(VectorOperators.LSHR, 2 * g + 1).and((byte) 1).lanewise(VectorOperators.LSHL, 4));
			((ShortVector) lo.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e);
			((ShortVector) lo.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 16);
			((ShortVector) hi.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e + 32);
			((ShortVector) hi.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 48);
			sc[so + 2 * g] = d * (float) WeightBytes.ubyte(scales, 2 * g);
			sc[so + 2 * g + 1] = d * (float) WeightBytes.ubyte(scales, 2 * g + 1);
			off[so + 2 * g] = dmin * (float) WeightBytes.ubyte(mins, 2 * g);
			off[so + 2 * g + 1] = dmin * (float) WeightBytes.ubyte(mins, 2 * g + 1);
		}
	}

	/** {@link #unpack} for Q6_K. */
	private static void unpackQ6K(MemorySegment raw, int row, int kb, int cols, short[] w, int wo, float[] sc,
			float[] off, int so) {
		// Stored unsigned (0..63); the offset of 32 is the activation-sum term.
		int bo = (row * (cols / 256) + kb) * 210;
		float d = f16(raw, bo + 208);
		for (int half = 0; half < 2; half++) {
			int qlOff = bo + half * 64;
			int scOff = bo + 192 + half * 8;
			int e = wo + half * 128;
			ByteVector ql = ByteVector.fromMemorySegment(BY, raw, qlOff, java.nio.ByteOrder.LITTLE_ENDIAN);
			ByteVector ql2 = ByteVector.fromMemorySegment(BY, raw, qlOff + 32, java.nio.ByteOrder.LITTLE_ENDIAN);
			ByteVector qh = ByteVector.fromMemorySegment(BY, raw, bo + 128 + half * 32, java.nio.ByteOrder.LITTLE_ENDIAN);
			ByteVector w0 = ql.and((byte) 0x0F).or(qh.lanewise(VectorOperators.LSHL, 4).and((byte) 0x30));
			ByteVector w1 = ql2.and((byte) 0x0F).or(qh.lanewise(VectorOperators.LSHL, 2).and((byte) 0x30));
			ByteVector w2 = ql.lanewise(VectorOperators.LSHR, 4).or(qh.and((byte) 0x30));
			ByteVector w3 = ql2.lanewise(VectorOperators.LSHR, 4).or(qh.lanewise(VectorOperators.LSHR, 2).and((byte) 0x30));
			((ShortVector) w0.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e);
			((ShortVector) w0.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 16);
			((ShortVector) w1.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e + 32);
			((ShortVector) w1.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 48);
			((ShortVector) w2.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e + 64);
			((ShortVector) w2.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 80);
			((ShortVector) w3.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e + 96);
			((ShortVector) w3.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 112);
			// The half's eight sub-blocks of 16, in order, take its eight scales in order.
			for (int jj = 0; jj < 8; jj++) {
				float s = d * raw.get(WeightBytes.BYTE, scOff + jj);
				sc[so + half * 8 + jj] = s;
				off[so + half * 8 + jj] = 32f * s;
			}
		}
	}

	/** {@link #unpack} for Q8_0. */
	private static void unpackQ8_0(MemorySegment raw, int row, int kb, int cols, short[] w, int wo, float[] sc,
			float[] off, int so) {
		int bo = (row * (cols / 32) + kb * 8) * 34;
		for (int k = 0; k < 8; k++) {
			int o = bo + k * 34;
			float d = f16(raw, o);
			int e = wo + k * 32;
			ByteVector v = ByteVector.fromMemorySegment(BY, raw, o + 2, java.nio.ByteOrder.LITTLE_ENDIAN);
			((ShortVector) v.convertShape(VectorOperators.B2S, S, 0)).intoArray(w, e);
			((ShortVector) v.convertShape(VectorOperators.B2S, S, 1)).intoArray(w, e + 16);
			sc[so + 2 * k] = d;
			sc[so + 2 * k + 1] = d;
			off[so + 2 * k] = 0f;
			off[so + 2 * k + 1] = 0f;
		}
	}
}
