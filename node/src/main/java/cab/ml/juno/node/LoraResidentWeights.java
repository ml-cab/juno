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

import java.util.logging.Logger;

/**
 * Shared GPU residency helpers for LoRA training and playback handlers.
 *
 * <p>Uploads dequantized (or dense host) projections to {@link ResidentWeightMatrix},
 * or packed blocks to {@link ResidentQ4KWeight} under playback MMQ
 * ({@link LoraMmqPolicy}). Closes partial uploads on VRAM failure, and routes
 * frozen forward / transpose through resident {@code sgemv} / {@code sgemvTranspose}
 * when present.
 *
 * <p>Training with {@link #microbatchSize()} {@code > 1} uploads FP32 so {@link GpuBlasOps} microbatched GEMM can run;
 * playback holds what is not packed in FP16 ({@link LoraMmqPolicy#holdsAsInference()}). Honors {@code juno.lora.train.device}:
 * {@code gpu} fails closed on upload OOM; {@code auto} logs and falls back to CPU.
 * VRAM OOM while microbatching retries FP16 via {@link LoraResidentUpload}.
 */
final class LoraResidentWeights {

	/** @see LoraMicrobatch#DEFAULT */
	static final int DEFAULT_MICROBATCH = LoraMicrobatch.DEFAULT;

	private LoraResidentWeights() {
	}

	/**
	 * Microbatch size for frozen linears. {@code 1} disables GEMM batching
	 * (sequential GEMV). Default {@link LoraMicrobatch#DEFAULT}.
	 */
	static int microbatchSize() {
		return LoraMicrobatch.current();
	}

	/** Upload host row-major matrix in {@link #expandedBytes} per weight. */
	static ResidentWeightMatrix upload(GpuMatVec gpu, float[] host, int rows, int cols) {
		return expandedBytes(gpu) == Short.BYTES
				? ResidentWeightMatrix.uploadHalf(gpu, host, rows, cols)
				: ResidentWeightMatrix.uploadFp32(gpu, host, rows, cols);
	}

	/** Bytes a weight takes in {@link #upload}: 2 (FP16) in playback and without microbatching, 4 (FP32) otherwise. */
	static int expandedBytes(GpuMatVec gpu) {
		return expandedBytes(gpu.supportsHalfResident());
	}

	/** {@link #expandedBytes(GpuMatVec)} on a backend that has FP16 kernels, or not. */
	static int expandedBytes(boolean supportsHalfResident) {
		boolean fp16 = LoraMmqPolicy.holdsAsInference() || microbatchSize() <= 1;
		return fp16 && supportsHalfResident ? Short.BYTES : Float.BYTES;
	}

	/** Dequantize then upload a GGUF projection. */
	static ResidentWeightMatrix uploadQuant(GpuMatVec gpu, GgufReader.QuantizedTensor t, int rows, int cols) {
		return upload(gpu, LlamaTransformerHandler.dequantize(t, rows, cols), rows, cols);
	}

	/**
	 * Upload a projection: as the file has it when {@code packed} is asked for and a packed kernel multiplies it
	 * ({@link MmqLayout}), else expanded ({@link #uploadQuant}).
	 */
	static UploadSlot uploadSlot(GpuMatVec gpu, GgufReader.QuantizedTensor t, int rows, int cols, boolean packed) {
		if (packed && DeviceQ4KMatrix.supports(t.type(), cols))
			return UploadSlot.q4(ResidentQ4KWeight.upload(gpu, t.bytes(), rows, cols, t.type()));
		return UploadSlot.fp(uploadQuant(gpu, t, rows, cols));
	}

	/** One projection on the device: exactly one of {@code q4} (packed) and {@code fp} (FP16 or FP32). */
	record UploadSlot(ResidentQ4KWeight q4, ResidentWeightMatrix fp) {
		static UploadSlot q4(ResidentQ4KWeight q4) {
			return new UploadSlot(q4, null);
		}

		static UploadSlot fp(ResidentWeightMatrix fp) {
			return new UploadSlot(null, fp);
		}

		float[] sgemv(float[] x) {
			return q4 != null ? q4.sgemv(x) : fp.sgemv(x);
		}

		void closeQuietly() {
			LoraResidentWeights.closeQuietly(q4);
			LoraResidentWeights.closeQuietly(fp);
		}
	}

	static void closeQuietly(ResidentWeightMatrix m) {
		if (m != null && !m.isClosed())
			m.close();
	}

	static void closeQuietly(ResidentQ4KWeight m) {
		if (m != null && !m.isClosed())
			m.close();
	}

	static void closeArray(ResidentWeightMatrix[] a) {
		if (a == null)
			return;
		for (ResidentWeightMatrix m : a)
			closeQuietly(m);
	}

	static void closeQ4Array(ResidentQ4KWeight[] a) {
		if (a == null)
			return;
		for (ResidentQ4KWeight m : a)
			closeQuietly(m);
	}

	static void closeSlots(UploadSlot[] a) {
		if (a == null)
			return;
		for (UploadSlot s : a)
			if (s != null)
				s.closeQuietly();
	}

	static boolean isVramOom(IllegalStateException ex) {
		String msg = ex.getMessage();
		return msg != null && (msg.contains("cudaMalloc") || msg.contains("hipMalloc"));
	}

	/**
	 * Close partial uploads after a failed upload attempt.
	 *
	 * @return {@code true} if the caller should continue on CPU (VRAM OOM under auto)
	 * @throws IllegalStateException when {@code --lora-train-device=gpu} and VRAM OOM,
	 *         or when the error is not a VRAM allocation failure
	 */
	static boolean tryRecoverFromUploadOom(IllegalStateException ex, Logger log, Runnable closer) {
		closer.run();
		if (!isVramOom(ex))
			throw ex;
		String mode = System.getProperty("juno.lora.train.device", LoraTrainDevice.AUTO);
		if (LoraTrainDevice.requireResident(mode)) {
			throw new IllegalStateException(
					"--lora-train-device=gpu: insufficient GPU VRAM for resident weights (" + ex.getMessage() + ")",
					ex);
		}
		log.warning("LoRA: insufficient GPU VRAM for resident weights (" + ex.getMessage()
				+ "). Using CPU quantised matmul.");
		LoraTrainNotices.add(LoraTrainNotices.CPU_RESIDENT);
		return true;
	}

	/** Frozen forward {@code W*x}: resident GPU when {@code dev != null}, else quantized CPU over the float activation. */
	static float[] matVec(GgufReader.QuantizedTensor quant, ResidentWeightMatrix dev, float[] x, int rows, int cols) {
		return matVec(quant, null, dev, x, rows, cols);
	}

	/**
	 * Frozen forward with optional Q4 MMQ slot. Prefers {@code q4}, then {@code fp},
	 * then quantized CPU.
	 */
	static float[] matVec(GgufReader.QuantizedTensor quant, ResidentQ4KWeight q4, ResidentWeightMatrix fp,
			float[] x, int rows, int cols) {
		if (q4 != null)
			return q4.sgemv(x);
		if (fp != null)
			return fp.sgemv(x);
		// Float activation: the backward pass differentiates exactly this product.
		return LlamaTransformerHandler.matVecFloatActivation(quant, x, 0, rows, cols);
	}

	/** Frozen forward over a slot: the device when {@code dev != null}, else quantized CPU over the float activation. */
	static float[] matVec(GgufReader.QuantizedTensor quant, UploadSlot dev, float[] x, int rows, int cols) {
		return dev != null ? dev.sgemv(x) : LlamaTransformerHandler.matVecFloatActivation(quant, x, 0, rows, cols);
	}

	/** Frozen transpose over a slot: packed weights have no transposed product, so they take the CPU's. */
	static float[] transposedMatVec(GgufReader.QuantizedTensor quant, UploadSlot dev, float[] g, int rows, int cols) {
		return transposedMatVec(quant, dev != null ? dev.fp() : null, g, rows, cols);
	}

	/** Frozen transpose {@code W^T*g}: resident GPU when {@code dev != null}, else quantized CPU. */
	static float[] transposedMatVec(GgufReader.QuantizedTensor quant, ResidentWeightMatrix dev, float[] g, int rows,
			int cols) {
		if (dev != null)
			return dev.sgemvTranspose(g);
		return LoraTrainableHandler.transposedMatVec(quant, g, rows, cols);
	}

	/**
	 * Microbatched frozen forward. Uses {@link GpuBlasOps} when {@code dev} is FP32-resident;
	 * otherwise sequential {@link #matVec}. Processes in windows of {@link #microbatchSize()}.
	 */
	static float[][] matVecBatch(GgufReader.QuantizedTensor quant, ResidentWeightMatrix dev, GpuBlasOps ops,
			float[][] X, int batch, int rows, int cols) {
		return matVecBatch(quant, null, dev, ops, X, batch, rows, cols);
	}

	/**
	 * Batched frozen forward: playback over FP16 weights multiplies the whole window at once, FP32 ones in microbatches,
	 * packed ones row by row.
	 */
	static float[][] matVecBatch(GgufReader.QuantizedTensor quant, ResidentQ4KWeight q4, ResidentWeightMatrix dev,
			GpuBlasOps ops, float[][] X, int batch, int rows, int cols) {
		if (batch <= 0)
			return new float[0][];
		if (q4 == null && dev != null && dev.isHalf() && LoraMmqPolicy.holdsAsInference())
			return dev.sgemmHalf(X.length == batch ? X : java.util.Arrays.copyOf(X, batch));
		if (q4 != null || dev == null || ops == null || !dev.supportsBatchedSgemm() || microbatchSize() <= 1) {
			float[][] Y = new float[batch][];
			for (int b = 0; b < batch; b++)
				Y[b] = matVec(quant, q4, dev, X[b], rows, cols);
			return Y;
		}
		int mb = microbatchSize();
		float[][] Y = new float[batch][];
		for (int start = 0; start < batch; start += mb) {
			int n = Math.min(mb, batch - start);
			float[][] slice = new float[n][];
			System.arraycopy(X, start, slice, 0, n);
			float[][] out = dev.sgemmBatch(ops, slice, n);
			System.arraycopy(out, 0, Y, start, n);
		}
		return Y;
	}

	/**
	 * Microbatched frozen transpose. Same fallback policy as {@link #matVecBatch}.
	 */
	static float[][] transposedMatVecBatch(GgufReader.QuantizedTensor quant, ResidentWeightMatrix dev, GpuBlasOps ops,
			float[][] G, int batch, int rows, int cols) {
		if (batch <= 0)
			return new float[0][];
		if (dev == null || ops == null || !dev.supportsBatchedSgemm() || microbatchSize() <= 1) {
			float[][] dX = new float[batch][];
			for (int b = 0; b < batch; b++)
				dX[b] = transposedMatVec(quant, dev, G[b], rows, cols);
			return dX;
		}
		int mb = microbatchSize();
		float[][] dX = new float[batch][];
		for (int start = 0; start < batch; start += mb) {
			int n = Math.min(mb, batch - start);
			float[][] slice = new float[n][];
			System.arraycopy(G, start, slice, 0, n);
			float[][] out = dev.sgemmTransposeBatch(ops, slice, n);
			System.arraycopy(out, 0, dX, start, n);
		}
		return dX;
	}

	/** Dense host forward {@code W*x} (Phi-3 / Qwen3 output projection). */
	static float[] matVecDense(float[] A, ResidentWeightMatrix dev, float[] x, int rows, int cols) {
		if (dev != null)
			return dev.sgemv(x);
		return LlamaTransformerHandler.matVec(A, x, rows, cols);
	}

	/** Dense host transpose {@code W^T*g}. */
	static float[] transposedMatVecDense(float[] A, ResidentWeightMatrix dev, float[] g, int rows, int cols) {
		if (dev != null)
			return dev.sgemvTranspose(g);
		float[] y = new float[cols];
		for (int c = 0; c < cols; c++) {
			float s = 0f;
			for (int r = 0; r < rows; r++)
				s += A[r * cols + c] * g[r];
			y[c] = s;
		}
		return y;
	}

	/** Contiguous row block {@code A[rowStart : rowStart+nRows, 0:cols]} in row-major {@code full}. */
	static float[] rowMajorSlice(float[] full, int rowStart, int nRows, int cols) {
		float[] out = new float[nRows * cols];
		System.arraycopy(full, rowStart * cols, out, 0, nRows * cols);
		return out;
	}
}
