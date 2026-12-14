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
 * The GGUF tensor types the fused packed-weight kernels multiply ({@link DeviceQ4KMatrix}, {@link Q4KMmqKernel},
 * {@link KQuantGemmKernel}, {@link BatchedDecodeKernels}), and how each is laid out on the device. Every kernel walks
 * a row in 256-weight super-blocks, so a matrix qualifies only when its column count is a multiple of 256; Q8_0, Q4_0
 * and IQ4_NL, whose blocks hold 32 weights, take eight blocks as one super-block.
 *
 * <p>Blocks whose file size would leave the kernels' loads unaligned are re-slotted at upload with zero pad bytes the
 * kernels never read: Q3_K (110 to 112 bytes, pad at the end), Q6_K (210 to 224, at the end), and the 32-weight Q8_0
 * (34 to 36), Q4_0 and IQ4_NL (18 to 20) blocks, whose two pad bytes follow the FP16 scale so the quants start 4-byte
 * aligned.
 * The device layouts are described in {@code mmq_lanes.cuh} and {@code q4k_gemv.cu}.
 */
enum MmqLayout {

	Q2_K(10, 256, 84, 84, 84),
	Q3_K(11, 256, 110, 112, 110),
	Q4_K(12, 256, 144, 144, 144),
	Q5_K(13, 256, 176, 176, 176),
	Q6_K(14, 256, 210, 224, 210),
	Q8_0(8, 32, 34, 36, 2),
	Q4_0(2, 32, 18, 20, 2),
	IQ4_NL(20, 32, 18, 20, 2);

	/** Weights per row step of every kernel. */
	static final int SUPER_BLOCK = 256;

	final int typeId;
	/** Weights per block of the file format. */
	final int blockWeights;
	/** Bytes per block in the file. */
	final int fileBlockBytes;
	/** Bytes per block on the device. */
	final int deviceBlockBytes;
	/** Where in a block the pad bytes go: {@link #fileBlockBytes} for the end. */
	private final int padAt;

	MmqLayout(int typeId, int blockWeights, int fileBlockBytes, int deviceBlockBytes, int padAt) {
		this.typeId = typeId;
		this.blockWeights = blockWeights;
		this.fileBlockBytes = fileBlockBytes;
		this.deviceBlockBytes = deviceBlockBytes;
		this.padAt = padAt;
	}

	/** The layout of {@code typeId}, or null when no fused kernel multiplies it. */
	static MmqLayout forType(int typeId) {
		for (MmqLayout l : values())
			if (l.typeId == typeId)
				return l;
		return null;
	}

	static MmqLayout require(int typeId) {
		MmqLayout l = forType(typeId);
		if (l == null)
			throw new IllegalArgumentException("No fused GEMV kernel for GGUF tensor type " + typeId);
		return l;
	}

	/** True when a {@code typeId} matrix of {@code cols} columns can be multiplied packed. */
	static boolean supports(int typeId, int cols) {
		return forType(typeId) != null && cols > 0 && cols % SUPER_BLOCK == 0;
	}

	void validateMatrix(int rows, int cols) {
		if (rows <= 0 || cols <= 0)
			throw new IllegalArgumentException(name() + " matrix " + rows + "x" + cols + " must be non-empty");
		if (cols % SUPER_BLOCK != 0)
			throw new IllegalArgumentException(
					name() + " packed kernels need cols divisible by " + SUPER_BLOCK + ", got " + cols);
	}

	/** File bytes of a {@code rows x cols} matrix. */
	long fileBytes(int rows, int cols) {
		return (long) rows * cols / blockWeights * fileBlockBytes;
	}

	/** Device bytes of a {@code rows x cols} matrix. */
	long deviceBytes(int rows, int cols) {
		return (long) rows * cols / blockWeights * deviceBlockBytes;
	}

	/** {@code raw} file blocks in the device layout: {@code raw} itself when the two are the same. */
	byte[] toDevice(byte[] raw) {
		if (raw.length % fileBlockBytes != 0)
			throw new IllegalArgumentException(
					name() + " raw length " + raw.length + " not a multiple of " + fileBlockBytes);
		if (deviceBlockBytes == fileBlockBytes)
			return raw;
		long blocks = raw.length / fileBlockBytes;
		long length = blocks * deviceBlockBytes;
		if (length > Integer.MAX_VALUE - 8)
			throw new IllegalArgumentException(name() + " device length overflows int for " + blocks + " blocks");
		byte[] out = new byte[(int) length];
		int pad = deviceBlockBytes - fileBlockBytes;
		for (int b = 0; b < blocks; b++) {
			int src = b * fileBlockBytes, dst = b * deviceBlockBytes;
			System.arraycopy(raw, src, out, dst, padAt);
			System.arraycopy(raw, src + padAt, out, dst + padAt + pad, fileBlockBytes - padAt);
		}
		return out;
	}
}
