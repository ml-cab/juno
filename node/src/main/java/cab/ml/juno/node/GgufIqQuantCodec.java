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
 * GGUF's importance-quantized formats (GGML tensor types 16 to 23 and 29): decoding to floats (load-time
 * dequantization, GPU upload) and the CPU matrix-vector product over the float activation.
 *
 * <p>Block layouts, little endian, {@code d} the FP16 block scale; 256 weights per block except IQ4_NL (32). Weights
 * come in groups of 8 (IQ3: two grid entries of 4) and sub-blocks of 32:
 * <pre>
 *   IQ2_XXS [d][qs:64]                        66 bytes  per sub-block two uint32: 4 grid bytes (IQ2XXS), then 4x7 sign
 *                                                       bits and a 4-bit scale s in bits 28..31; w = d*(0.5+s)/4*g*sign
 *   IQ2_XS  [d][qs:64][scales:8]              74 bytes  per group a uint16: 9-bit grid index (IQ2XS), 7-bit sign index;
 *                                                       one scale nibble per 16 weights; w = d*(0.5+s)/4*g*sign
 *   IQ2_S   [d][qs:32][signs:32][qh:8][sc:8]  82 bytes  per group a grid byte plus 2 bits of qh (IQ2S, 10-bit index) and
 *                                                       a sign byte; one scale nibble per 16 weights
 *   IQ3_XXS [d][qs:64][ss:32]                 98 bytes  per group two grid bytes (IQ3XXS); per sub-block a uint32 of
 *                                                       4x7 sign bits and a 4-bit scale s; w = d*(0.5+s)/2*g*sign
 *   IQ3_S   [d][qs:64][qh:8][signs:32][sc:4] 110 bytes  per group two grid bytes plus a qh bit each (IQ3S, 9-bit
 *                                                       index) and a sign byte; one scale nibble per sub-block,
 *                                                       w = d*(1+2s)*g*sign
 *   IQ1_S   [d][qs:32][qh:16]                 50 bytes  per sub-block a uint16: 3 index bits per group, a 3-bit scale s
 *                                                       and the delta sign; w = d*(2s+1)*(g+delta), delta = +-1/8
 *   IQ1_M   [qs:32][qh:16][sc:8]              56 bytes  per group 3 index bits and a delta sign bit in qh; 3-bit scales
 *                                                       per 16 weights; d is the top nibbles of the four uint16 scales
 *   IQ4_NL  [d][qs:16]                        18 bytes  w = d*v[q] (v: the 16 IQ4NL values), nibbles as in Q4_0
 *   IQ4_XS  [d][sh:2][sl:4][qs:128]          136 bytes  6-bit scale per sub-block (4 low bits in sl, 2 high in sh),
 *                                                       w = d*(s-32)*v[q]
 * </pre>
 * where g is a grid magnitude ({@link GgufIqGrids}) and the sign of an IQ2_XXS, IQ2_XS or IQ3_XXS group comes from
 * its 7-bit sign index ({@link GgufIqGrids#signs}). Each weight is rounded as written, factor by factor from the left:
 * the block scale times the sub-block factor, then the grid value, then the sign.
 *
 * <p>Weights are read from their {@link MemorySegment} one row (or chunk of blocks) at a time through
 * {@link WeightBytes#row}, and each format's block loop is a method of its own.
 */
final class GgufIqQuantCodec {

	static final int TYPE_IQ2_XXS = 16;
	static final int TYPE_IQ2_XS = 17;
	static final int TYPE_IQ3_XXS = 18;
	static final int TYPE_IQ1_S = 19;
	static final int TYPE_IQ4_NL = 20;
	static final int TYPE_IQ3_S = 21;
	static final int TYPE_IQ2_S = 22;
	static final int TYPE_IQ4_XS = 23;
	static final int TYPE_IQ1_M = 29;

	private static final float IQ1_DELTA = 0.125f;

	/** Blocks decoded per row copy when a whole tensor is decoded. */
	private static final int CHUNK_BLOCKS = 1024;

	/** Per-thread decoded row of {@link #matVec}; grown on demand, never shrunk. */
	private static final ThreadLocal<float[]> ROW = ThreadLocal.withInitial(() -> new float[0]);

	private GgufIqQuantCodec() {
	}

	static boolean handles(int type) {
		return switch (type) {
		case TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ3_XXS, TYPE_IQ1_S, TYPE_IQ4_NL, TYPE_IQ3_S, TYPE_IQ2_S, TYPE_IQ4_XS,
				TYPE_IQ1_M -> true;
		default -> false;
		};
	}

	/** Weights per block: 32 for IQ4_NL, 256 for the others. */
	static int blockWeights(int type) {
		return type == TYPE_IQ4_NL ? 32 : 256;
	}

	/** Bytes per block. */
	static int blockBytes(int type) {
		return switch (type) {
		case TYPE_IQ2_XXS -> 66;
		case TYPE_IQ2_XS -> 74;
		case TYPE_IQ3_XXS -> 98;
		case TYPE_IQ1_S -> 50;
		case TYPE_IQ4_NL -> 18;
		case TYPE_IQ3_S -> 110;
		case TYPE_IQ2_S -> 82;
		case TYPE_IQ4_XS -> 136;
		case TYPE_IQ1_M -> 56;
		default -> throw new IllegalArgumentException("Not an IQ format: GGUF tensor type " + type);
		};
	}

	/** Encoded size of {@code nelems} weights; {@code nelems} must be a whole number of blocks. */
	static long encodedBytes(int type, long nelems) {
		int bw = blockWeights(type);
		if (nelems % bw != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + bw + " weights, got " + nelems);
		return nelems / bw * blockBytes(type);
	}

	/** The first {@code nelems} weights of {@code w}, decoded in order. */
	static float[] decode(MemorySegment w, int type, long nelems) {
		long bytes = encodedBytes(type, nelems);
		if (nelems > Integer.MAX_VALUE - 8)
			throw new IllegalArgumentException("Tensor of " + nelems + " weights does not fit a float[]");
		if (w.byteSize() < bytes)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + ": " + nelems + " weights need " + bytes + " bytes, have " + w.byteSize());
		int bb = blockBytes(type);
		int bw = blockWeights(type);
		int blocks = (int) (nelems / bw);
		float[] out = new float[(int) nelems];
		for (int b0 = 0; b0 < blocks; b0 += CHUNK_BLOCKS) {
			int n = Math.min(CHUNK_BLOCKS, blocks - b0);
			byte[] raw = WeightBytes.row(w, (long) b0 * bb, n * bb);
			decodeBlocks(type, raw, n, out, b0 * bw);
		}
		return out;
	}

	/**
	 * {@code y[r - rowStart] = sum_c W[r][c] * x[c]} for rows {@code [rowStart, rowEnd)} of the row-major
	 * {@code rows x cols} matrix in {@code w}: each row decoded with {@link #decode}'s arithmetic, then a dot in column
	 * order, so a row's result is the dot of its decoded weights.
	 */
	static float[] matVec(MemorySegment w, int type, float[] x, int rowStart, int rowEnd, int cols) {
		int bw = blockWeights(type);
		if (cols % bw != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + bw + " columns, got " + cols);
		int blocksPerRow = cols / bw;
		int bytesPerRow = blocksPerRow * blockBytes(type);
		float[] y = new float[rowEnd - rowStart];
		CpuThreads.forEach(rowEnd - rowStart, r -> {
			byte[] raw = WeightBytes.row(w, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			float[] row = decodedRow(cols);
			decodeBlocks(type, raw, blocksPerRow, row, 0);
			float acc = 0f;
			for (int c = 0; c < cols; c++)
				acc += row[c] * x[c];
			y[r] = acc;
		});
		return y;
	}

	/**
	 * Row {@code row} of the row-major matrix in {@code w} with {@code cols} columns, decoded into {@code out[0..cols)}
	 * with {@link #decode}'s arithmetic (LoRA training's transposed product reads the weights row by row).
	 */
	static void decodeRow(MemorySegment w, int type, int row, int cols, float[] out) {
		int bw = blockWeights(type);
		if (cols % bw != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + bw + " columns, got " + cols);
		int blocks = cols / bw;
		int bytesPerRow = blocks * blockBytes(type);
		decodeBlocks(type, WeightBytes.row(w, (long) row * bytesPerRow, bytesPerRow), blocks, out, 0);
	}

	private static float[] decodedRow(int cols) {
		float[] b = ROW.get();
		if (b.length < cols) {
			b = new float[cols];
			ROW.set(b);
		}
		return b;
	}

	/** Decodes {@code blocks} blocks starting at {@code raw[0]} into {@code out[o..)}. */
	private static void decodeBlocks(int type, byte[] raw, int blocks, float[] out, int o) {
		switch (type) {
		case TYPE_IQ2_XXS -> decodeIq2Xxs(raw, blocks, out, o);
		case TYPE_IQ2_XS -> decodeIq2Xs(raw, blocks, out, o);
		case TYPE_IQ3_XXS -> decodeIq3Xxs(raw, blocks, out, o);
		case TYPE_IQ1_S -> decodeIq1S(raw, blocks, out, o);
		case TYPE_IQ4_NL -> decodeIq4Nl(raw, blocks, out, o);
		case TYPE_IQ3_S -> decodeIq3S(raw, blocks, out, o);
		case TYPE_IQ2_S -> decodeIq2S(raw, blocks, out, o);
		case TYPE_IQ4_XS -> decodeIq4Xs(raw, blocks, out, o);
		case TYPE_IQ1_M -> decodeIq1M(raw, blocks, out, o);
		default -> throw new IllegalArgumentException("Not an IQ format: GGUF tensor type " + type);
		}
	}

	/** 8 weights {@code db * g[j]} of an 8-byte grid entry, weight {@code j} negated where sign bit {@code j} is set. */
	private static void put8(float[] out, int o, float db, long grid, int signs) {
		for (int j = 0; j < 8; j++) {
			float v = db * (int) (grid >>> (8 * j) & 0xFF);
			out[o + j] = (signs >>> j & 1) != 0 ? -v : v;
		}
	}

	/** 4 weights {@code db * g[j]} of a 4-byte grid entry, weight {@code j} negated where sign bit {@code j} is set. */
	private static void put4(float[] out, int o, float db, int grid, int signs) {
		for (int j = 0; j < 4; j++) {
			float v = db * (grid >>> (8 * j) & 0xFF);
			out[o + j] = (signs >>> j & 1) != 0 ? -v : v;
		}
	}

	private static void decodeIq2Xxs(byte[] raw, int blocks, float[] out, int o) {
		long[] grid = GgufIqGrids.IQ2XXS;
		for (int b = 0, p = 0; b < blocks; b++, p += 66) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int q = p + 2 + 8 * ib;
				int aux = le32(raw, q + 4);
				float db = d * (0.5f + (aux >>> 28)) * 0.25f;
				for (int l = 0; l < 4; l++)
					put8(out, o + 8 * l, db, grid[raw[q + l] & 0xFF], GgufIqGrids.signs(aux >>> (7 * l) & 127));
			}
		}
	}

	private static void decodeIq2Xs(byte[] raw, int blocks, float[] out, int o) {
		long[] grid = GgufIqGrids.IQ2XS;
		for (int b = 0, p = 0; b < blocks; b++, p += 74) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int sc = raw[p + 66 + ib] & 0xFF;
				float db0 = d * (0.5f + (sc & 0xF)) * 0.25f;
				float db1 = d * (0.5f + (sc >>> 4)) * 0.25f;
				for (int l = 0; l < 4; l++) {
					int q = le16(raw, p + 2 + 2 * (4 * ib + l)) & 0xFFFF;
					put8(out, o + 8 * l, l < 2 ? db0 : db1, grid[q & 511], GgufIqGrids.signs(q >>> 9));
				}
			}
		}
	}

	private static void decodeIq2S(byte[] raw, int blocks, float[] out, int o) {
		long[] grid = GgufIqGrids.IQ2S;
		for (int b = 0, p = 0; b < blocks; b++, p += 82) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int sc = raw[p + 74 + ib] & 0xFF;
				int qh = raw[p + 66 + ib] & 0xFF;
				float db0 = d * (0.5f + (sc & 0xF)) * 0.25f;
				float db1 = d * (0.5f + (sc >>> 4)) * 0.25f;
				for (int l = 0; l < 4; l++) {
					int idx = (raw[p + 2 + 4 * ib + l] & 0xFF) | (qh << (8 - 2 * l) & 0x300);
					int signs = raw[p + 34 + 4 * ib + l] & 0xFF;
					put8(out, o + 8 * l, l < 2 ? db0 : db1, grid[idx], signs);
				}
			}
		}
	}

	private static void decodeIq3Xxs(byte[] raw, int blocks, float[] out, int o) {
		int[] grid = GgufIqGrids.IQ3XXS;
		for (int b = 0, p = 0; b < blocks; b++, p += 98) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int q = p + 2 + 8 * ib;
				int aux = le32(raw, p + 66 + 4 * ib);
				float db = d * (0.5f + (aux >>> 28)) * 0.5f;
				for (int l = 0; l < 4; l++) {
					int signs = GgufIqGrids.signs(aux >>> (7 * l) & 127);
					put4(out, o + 8 * l, db, grid[raw[q + 2 * l] & 0xFF], signs);
					put4(out, o + 8 * l + 4, db, grid[raw[q + 2 * l + 1] & 0xFF], signs >>> 4);
				}
			}
		}
	}

	private static void decodeIq3S(byte[] raw, int blocks, float[] out, int o) {
		int[] grid = GgufIqGrids.IQ3S;
		for (int b = 0, p = 0; b < blocks; b++, p += 110) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int sc = raw[p + 106 + ib / 2] & 0xFF;
				float db = d * (1 + 2 * ((ib & 1) == 0 ? sc & 0xF : sc >>> 4));
				int qh = raw[p + 66 + ib] & 0xFF;
				for (int l = 0; l < 4; l++) {
					int q = p + 2 + 8 * ib + 2 * l;
					int signs = raw[p + 74 + 4 * ib + l] & 0xFF;
					int i1 = (raw[q] & 0xFF) | (qh << (8 - 2 * l) & 256);
					int i2 = (raw[q + 1] & 0xFF) | (qh << (7 - 2 * l) & 256);
					put4(out, o + 8 * l, db, grid[i1], signs);
					put4(out, o + 8 * l + 4, db, grid[i2], signs >>> 4);
				}
			}
		}
	}

	private static void decodeIq1S(byte[] raw, int blocks, float[] out, int o) {
		long[] grid = GgufIqGrids.IQ1S;
		for (int b = 0, p = 0; b < blocks; b++, p += 50) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int qh = le16(raw, p + 34 + 2 * ib) & 0xFFFF;
				float dl = d * (2 * (qh >>> 12 & 7) + 1);
				float delta = (qh & 0x8000) != 0 ? -IQ1_DELTA : IQ1_DELTA;
				for (int l = 0; l < 4; l++) {
					long g = grid[(raw[p + 2 + 4 * ib + l] & 0xFF) | (qh >>> (3 * l) & 7) << 8];
					for (int j = 0; j < 8; j++)
						out[o + 8 * l + j] = dl * ((byte) (g >>> (8 * j)) + delta);
				}
			}
		}
	}

	private static void decodeIq1M(byte[] raw, int blocks, float[] out, int o) {
		long[] grid = GgufIqGrids.IQ1S;
		for (int b = 0, p = 0; b < blocks; b++, p += 56) {
			// d: the top nibbles of the four scale words, lowest first
			int bits = (le16(raw, p + 48) & 0xF000) >>> 12 | (le16(raw, p + 50) & 0xF000) >>> 8
					| (le16(raw, p + 52) & 0xF000) >>> 4 | le16(raw, p + 54) & 0xF000;
			float d = GgufReader.f16ToF32((short) bits);
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int sc = le16(raw, p + 48 + 2 * (ib / 2)) & 0xFFFF;
				int sh = 6 * (ib & 1);
				float dl1 = d * (2 * (sc >>> sh & 7) + 1);
				float dl2 = d * (2 * (sc >>> (sh + 3) & 7) + 1);
				int qh0 = raw[p + 32 + 2 * ib] & 0xFF;
				int qh1 = raw[p + 33 + 2 * ib] & 0xFF;
				int q = p + 4 * ib;
				putIq1(out, o, dl1, grid[(raw[q] & 0xFF) | (qh0 << 8 & 0x700)], (qh0 & 0x08) != 0);
				putIq1(out, o + 8, dl1, grid[(raw[q + 1] & 0xFF) | (qh0 << 4 & 0x700)], (qh0 & 0x80) != 0);
				putIq1(out, o + 16, dl2, grid[(raw[q + 2] & 0xFF) | (qh1 << 8 & 0x700)], (qh1 & 0x08) != 0);
				putIq1(out, o + 24, dl2, grid[(raw[q + 3] & 0xFF) | (qh1 << 4 & 0x700)], (qh1 & 0x80) != 0);
			}
		}
	}

	/** 8 weights {@code dl * (g[j] + delta)} of an IQ1 grid entry (signed bytes), delta -1/8 or +1/8. */
	private static void putIq1(float[] out, int o, float dl, long grid, boolean negativeDelta) {
		float delta = negativeDelta ? -IQ1_DELTA : IQ1_DELTA;
		for (int j = 0; j < 8; j++)
			out[o + j] = dl * ((byte) (grid >>> (8 * j)) + delta);
	}

	private static void decodeIq4Nl(byte[] raw, int blocks, float[] out, int o) {
		byte[] v = GgufIqGrids.IQ4NL_VALUES;
		for (int b = 0, p = 0; b < blocks; b++, p += 18, o += 32) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int j = 0; j < 16; j++) {
				int q = raw[p + 2 + j] & 0xFF;
				out[o + j] = d * v[q & 0xF];
				out[o + j + 16] = d * v[q >>> 4];
			}
		}
	}

	private static void decodeIq4Xs(byte[] raw, int blocks, float[] out, int o) {
		byte[] v = GgufIqGrids.IQ4NL_VALUES;
		for (int b = 0, p = 0; b < blocks; b++, p += 136) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			int sh = le16(raw, p + 2) & 0xFFFF;
			for (int ib = 0; ib < 8; ib++, o += 32) {
				int ls = (raw[p + 4 + ib / 2] >>> (4 * (ib & 1)) & 0xF) | (sh >>> (2 * ib) & 3) << 4;
				float dl = d * (ls - 32);
				int q0 = p + 8 + 16 * ib;
				for (int j = 0; j < 16; j++) {
					int q = raw[q0 + j] & 0xFF;
					out[o + j] = dl * v[q & 0xF];
					out[o + j + 16] = dl * v[q >>> 4];
				}
			}
		}
	}

	private static short le16(byte[] raw, int p) {
		return (short) ((raw[p] & 0xFF) | (raw[p + 1] & 0xFF) << 8);
	}

	private static int le32(byte[] raw, int p) {
		return (raw[p] & 0xFF) | (raw[p + 1] & 0xFF) << 8 | (raw[p + 2] & 0xFF) << 16 | (raw[p + 3] & 0xFF) << 24;
	}
}
