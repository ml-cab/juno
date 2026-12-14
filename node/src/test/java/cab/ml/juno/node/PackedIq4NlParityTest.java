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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.lang.foreign.MemorySegment;
import java.util.Random;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Packed IQ4_NL weights on CUDA through {@link CudaMatVec}, against the CPU IQ4_NL decoder
 * ({@link GgufIqQuantCodec#decode}, the weights in FP32), at batch widths on both sides of the serial / batched-GEMM
 * threshold (eight rows):
 *
 * <ul>
 * <li>up to eight rows take the rows GEMV; each row equals the lone GEMV's bit for bit, and so does every row of a
 * wider decode batch ({@link CudaMatVec#sgemmDecode});
 * <li>more rows take the FP16 window and the tiled GEMM; each row equals the lone GEMV on the same FP16-rounded row up
 * to the float accumulation order;
 * <li>every row lies within the band Q8_1 activation rounding allows around the decoder's product;
 * <li>with activations Q8_1 holds exactly, every route equals the exact product up to float rounding, which a wrong
 * entry in the 16-value table or a swapped nibble would exceed by two orders of magnitude.
 * </ul>
 */
@Tag("gpu")
@DisplayName("Packed IQ4_NL MMQ parity")
class PackedIq4NlParityTest {

	static final int TYPE = 20;
	/** FP16 block scale of the random blocks: weights within about [-1, 1]. */
	private static final float D = 0.008f;
	/** {rows, cols}. */
	private static final int[][] SHAPES = { { 512, 512 }, { 1376, 512 }, { 512, 1536 }, { 100, 256 } };

	private static GpuContext ctx;
	private static CudaMatVec mv;

	@BeforeAll
	static void init() {
		assumeTrue(CudaAvailability.isAvailable(), "No CUDA - skipping");
		assumeTrue(CudaDriverBindings.isAvailable(), "No CUDA driver API - skipping");
		ctx = GpuContext.init(0);
		mv = new CudaMatVec(ctx);
		assumeTrue(mv.supportsQ4KMmq(), "packed-weight GEMV kernels unavailable");
		assertThat(KQuantGemmKernel.tryLoad()).as("tiled GEMM kernels load").isNotNull();
		assertThat(BatchedDecodeKernels.tryLoad()).as("rows GEMV kernels load").isNotNull();
	}

	@AfterAll
	static void destroy() {
		if (mv != null)
			mv.releaseScratch();
		if (ctx != null)
			ctx.close();
	}

	@ParameterizedTest(name = "W={0}")
	@ValueSource(ints = { 1, 2, 8, 9, 16, 64, 512 })
	@DisplayName("matches the CPU decoder within the Q8_1 band, and the lone GEMV")
	void matchesDecoderAndGemv(int batch) {
		Random rnd = new Random(59L + batch);
		for (int[] shape : SHAPES) {
			int rows = shape[0], cols = shape[1];
			byte[] raw = randomBlocks(rnd, rows, cols);
			float[] w = decode(raw, rows, cols);
			float[][] x = PackedMmqTypesParityTest.randomRows(rnd, batch, cols);
			float[] sigma = q8NoiseSigma(w, rows, cols);
			try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, TYPE)) {
				float[][] got = mv.sgemm(a, x);
				for (int b = 0; b < batch; b++) {
					String where = rows + "x" + cols + " W=" + batch + " row " + b;
					float[] oracle = PackedMmqTypesParityTest.dot(w, x[b], rows, cols);
					if (batch <= 8) {
						assertThat(got[b]).as(where + " vs lone GEMV, bit for bit").containsExactly(mv.sgemv(a, x[b]));
					} else {
						float[] gemv = mv.sgemv(a, PackedMmqTypesParityTest.fp16(x[b]));
						for (int r = 0; r < rows; r++)
							assertThat(got[b][r]).as(where + " out " + r + " vs GEMV on the FP16 row")
									.isCloseTo(gemv[r], within(Math.max(2e-4f, Math.abs(gemv[r]) * 2e-5f)));
					}
					for (int r = 0; r < rows; r++)
						assertThat(got[b][r]).as(where + " out " + r + " vs decoder").isCloseTo(oracle[r],
								within(Math.max(6f * sigma[r], Q4KMmqParityTest.q8Tol(oracle[r]))));
				}
			}
		}
	}

	@Test
	@DisplayName("a decode batch wider than eight rows is the lone GEMV per row, bit for bit")
	void wideDecodeBatchIsTheLoneGemvPerRow() {
		int rows = 1376, cols = 512, batch = 19;
		Random rnd = new Random(61);
		byte[] raw = randomBlocks(rnd, rows, cols);
		float[][] x = PackedMmqTypesParityTest.randomRows(rnd, batch, cols);
		try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, TYPE)) {
			float[][] got = mv.sgemmDecode(a, x);
			for (int b = 0; b < batch; b++)
				assertThat(got[b]).as("row " + b).containsExactly(mv.sgemv(a, x[b]));
		}
	}

	@ParameterizedTest(name = "W={0}")
	@ValueSource(ints = { 1, 8, 9, 64 })
	@DisplayName("with exactly quantized activations every route equals the exact product to float rounding")
	void exactActivationsGiveTheExactProduct(int batch) {
		Random rnd = new Random(67L + batch);
		for (int[] shape : SHAPES) {
			int rows = shape[0], cols = shape[1];
			byte[] raw = randomBlocks(rnd, rows, cols);
			float[] w = decode(raw, rows, cols);
			float[][] x = exactQ8Rows(rnd, batch, cols);
			try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, TYPE)) {
				float[][] got = mv.sgemm(a, x);
				for (int b = 0; b < batch; b++) {
					for (int r = 0; r < rows; r++) {
						double exact = 0, mass = 0;
						for (int c = 0; c < cols; c++) {
							double t = (double) w[r * cols + c] * x[b][c];
							exact += t;
							mass += Math.abs(t);
						}
						assertThat((double) got[b][r]).as(rows + "x" + cols + " W=" + batch + " row " + b + " out " + r)
								.isCloseTo(exact, within(1e-5 * mass + 1e-6));
					}
				}
			}
		}
	}

	@Test
	@DisplayName("the dequant-to-FP16 route matches the decoder")
	void dequantRouteMatchesDecoder() {
		int rows = 384, cols = 768, batch = 24;
		Random rnd = new Random(71);
		byte[] raw = randomBlocks(rnd, rows, cols);
		float[] w = decode(raw, rows, cols);
		float[][] x = PackedMmqTypesParityTest.randomRows(rnd, batch, cols);
		mv.dequantizeBatchedKQuant(true);
		try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, TYPE)) {
			float[][] got = mv.sgemm(a, x);
			for (int b = 0; b < batch; b++) {
				float[] oracle = PackedMmqTypesParityTest.dot(w, PackedMmqTypesParityTest.fp16(x[b]), rows, cols);
				for (int r = 0; r < rows; r++)
					assertThat(got[b][r]).as("row " + b + " out " + r)
							.isCloseTo(oracle[r], within(Math.max(2e-2f, Math.abs(oracle[r]) * 5e-3f)));
			}
		} finally {
			mv.dequantizeBatchedKQuant(false);
		}
	}

	// ── helpers ────────────────────────────────────────────────────────────────

	/** Random IQ4_NL blocks (18 bytes: FP16 d, then 16 nibble pairs) with d = {@value #D}: every code appears. */
	static byte[] randomBlocks(Random rnd, int rows, int cols) {
		byte[] raw = new byte[Math.toIntExact(GgufReader.rawByteCount(TYPE, (long) rows * cols))];
		rnd.nextBytes(raw);
		short h = Float.floatToFloat16(D);
		for (int o = 0; o < raw.length; o += 18) {
			raw[o] = (byte) h;
			raw[o + 1] = (byte) (h >> 8);
		}
		return raw;
	}

	private static float[] decode(byte[] raw, int rows, int cols) {
		return GgufIqQuantCodec.decode(MemorySegment.ofArray(raw), TYPE, (long) rows * cols);
	}

	/**
	 * Rows Q8_1 packs without rounding, in FP32 and after the FP16 window: every value is q / 128 with q an integer in
	 * [-127, 127], and each 32-value block holds a +-127, so its scale is exactly 1/128 and every quotient an integer.
	 */
	private static float[][] exactQ8Rows(Random rnd, int batch, int cols) {
		float[][] x = new float[batch][cols];
		for (float[] row : x) {
			for (int i = 0; i < cols; i++)
				row[i] = (rnd.nextInt(255) - 127) / 128f;
			for (int blk = 0; blk < cols; blk += 32)
				row[blk + rnd.nextInt(32)] = (rnd.nextBoolean() ? 127 : -127) / 128f;
		}
		return x;
	}

	/** As {@link KQuantGemmParityTest}: the standard deviation of Q8_1 activation rounding per output row. */
	private static float[] q8NoiseSigma(float[] w, int rows, int cols) {
		float[] sigma = new float[rows];
		for (int r = 0; r < rows; r++) {
			double ss = 0;
			for (int c = 0; c < cols; c++) {
				double v = w[r * cols + c];
				ss += v * v;
			}
			sigma[r] = (float) (Math.sqrt(ss) / 127.0 / Math.sqrt(12.0));
		}
		return sigma;
	}
}
