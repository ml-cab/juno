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
 * GGUF's 32-weight block formats Q4_0, Q4_1, Q5_0 and Q5_1 (tensor types 2, 3, 6, 7): decoding to floats (load-time
 * dequantization, GPU upload) and the CPU matrix-vector product over the float activation.
 *
 * <p>Block layouts, little endian, {@code d} the FP16 scale, {@code m} the FP16 minimum, {@code qh} the 32 fifth bits
 * as one {@code uint32}, {@code qs} 16 bytes of nibbles (weight {@code j} in the low nibble of byte {@code j}, weight
 * {@code j + 16} in its high nibble):
 * <pre>
 *   Q4_0  [d][qs]        18 bytes   w = (q - 8) * d
 *   Q4_1  [d][m][qs]     20 bytes   w = q * d + m
 *   Q5_0  [d][qh][qs]    22 bytes   w = ((q | bit << 4) - 16) * d
 *   Q5_1  [d][m][qh][qs] 24 bytes   w = (q | bit << 4) * d + m
 * </pre>
 * where {@code bit} is bit {@code j} of {@code qh} for weight {@code j}. Each weight is rounded as written: the integer
 * times the scale, then the minimum added.
 *
 * <p>Weights are read from their {@link MemorySegment} one row (or chunk of blocks) at a time through
 * {@link WeightBytes#row}, and each format's block loop is a method of its own.
 */
final class GgufLegacyQuantCodec {

	static final int TYPE_Q4_0 = 2;
	static final int TYPE_Q4_1 = 3;
	static final int TYPE_Q5_0 = 6;
	static final int TYPE_Q5_1 = 7;

	/** Weights per block in all four formats. */
	static final int BLOCK = 32;

	/** Blocks decoded per row copy when a whole tensor is decoded. */
	private static final int CHUNK_BLOCKS = 4096;

	/** Per-thread decoded row of {@link #matVec}; grown on demand, never shrunk. */
	private static final ThreadLocal<float[]> ROW = ThreadLocal.withInitial(() -> new float[0]);

	private GgufLegacyQuantCodec() {
	}

	static boolean handles(int type) {
		return type == TYPE_Q4_0 || type == TYPE_Q4_1 || type == TYPE_Q5_0 || type == TYPE_Q5_1;
	}

	/** Bytes per 32-weight block. */
	static int blockBytes(int type) {
		return switch (type) {
		case TYPE_Q4_0 -> 18;
		case TYPE_Q4_1 -> 20;
		case TYPE_Q5_0 -> 22;
		case TYPE_Q5_1 -> 24;
		default -> throw new IllegalArgumentException("Not a 32-weight block format: GGUF tensor type " + type);
		};
	}

	/** Encoded size of {@code nelems} weights; {@code nelems} must be a whole number of blocks. */
	static long encodedBytes(int type, long nelems) {
		if (nelems % BLOCK != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + BLOCK + " weights, got " + nelems);
		return nelems / BLOCK * blockBytes(type);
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
		int blocks = (int) (nelems / BLOCK);
		float[] out = new float[(int) nelems];
		for (int b0 = 0; b0 < blocks; b0 += CHUNK_BLOCKS) {
			int n = Math.min(CHUNK_BLOCKS, blocks - b0);
			byte[] raw = WeightBytes.row(w, (long) b0 * bb, n * bb);
			decodeBlocks(type, raw, n, out, b0 * BLOCK);
		}
		return out;
	}

	/**
	 * {@code y[r - rowStart] = sum_c W[r][c] * x[c]} for rows {@code [rowStart, rowEnd)} of the row-major
	 * {@code rows x cols} matrix in {@code w}: each row decoded with {@link #decode}'s arithmetic, then a dot in column
	 * order, so a row's result is the dot of its decoded weights.
	 */
	static float[] matVec(MemorySegment w, int type, float[] x, int rowStart, int rowEnd, int cols) {
		if (cols % BLOCK != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + BLOCK + " columns, got " + cols);
		int bb = blockBytes(type);
		int blocksPerRow = cols / BLOCK;
		int bytesPerRow = blocksPerRow * bb;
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
		if (cols % BLOCK != 0)
			throw new IllegalArgumentException(
					"GGUF tensor type " + type + " needs a multiple of " + BLOCK + " columns, got " + cols);
		int blocks = cols / BLOCK;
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
		case TYPE_Q4_0 -> decodeQ4_0(raw, blocks, out, o);
		case TYPE_Q4_1 -> decodeQ4_1(raw, blocks, out, o);
		case TYPE_Q5_0 -> decodeQ5_0(raw, blocks, out, o);
		case TYPE_Q5_1 -> decodeQ5_1(raw, blocks, out, o);
		default -> throw new IllegalArgumentException("Not a 32-weight block format: GGUF tensor type " + type);
		}
	}

	private static void decodeQ4_0(byte[] raw, int blocks, float[] out, int o) {
		for (int b = 0, p = 0; b < blocks; b++, p += 18, o += BLOCK) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			for (int j = 0; j < 16; j++) {
				int q = raw[p + 2 + j] & 0xFF;
				out[o + j] = ((q & 0xF) - 8) * d;
				out[o + j + 16] = ((q >>> 4) - 8) * d;
			}
		}
	}

	private static void decodeQ4_1(byte[] raw, int blocks, float[] out, int o) {
		for (int b = 0, p = 0; b < blocks; b++, p += 20, o += BLOCK) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			float m = GgufReader.f16ToF32(le16(raw, p + 2));
			for (int j = 0; j < 16; j++) {
				int q = raw[p + 4 + j] & 0xFF;
				out[o + j] = (q & 0xF) * d + m;
				out[o + j + 16] = (q >>> 4) * d + m;
			}
		}
	}

	private static void decodeQ5_0(byte[] raw, int blocks, float[] out, int o) {
		for (int b = 0, p = 0; b < blocks; b++, p += 22, o += BLOCK) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			int qh = le32(raw, p + 2);
			for (int j = 0; j < 16; j++) {
				int q = raw[p + 6 + j] & 0xFF;
				out[o + j] = (((q & 0xF) | ((qh >>> j) & 1) << 4) - 16) * d;
				out[o + j + 16] = (((q >>> 4) | ((qh >>> (j + 16)) & 1) << 4) - 16) * d;
			}
		}
	}

	private static void decodeQ5_1(byte[] raw, int blocks, float[] out, int o) {
		for (int b = 0, p = 0; b < blocks; b++, p += 24, o += BLOCK) {
			float d = GgufReader.f16ToF32(le16(raw, p));
			float m = GgufReader.f16ToF32(le16(raw, p + 2));
			int qh = le32(raw, p + 4);
			for (int j = 0; j < 16; j++) {
				int q = raw[p + 8 + j] & 0xFF;
				out[o + j] = ((q & 0xF) | ((qh >>> j) & 1) << 4) * d + m;
				out[o + j + 16] = ((q >>> 4) | ((qh >>> (j + 16)) & 1) << 4) * d + m;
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
