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

import java.util.Arrays;
import java.util.Random;
import java.util.stream.Stream;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Packed Q2_K, Q3_K, Q8_0 and Q4_0 weights on CUDA through {@link CudaMatVec}, against the CPU dequantize oracle
 * ({@link LlamaTransformerHandler#dequantize}, the weights in FP32 dotted in FP32), at batch widths on both sides of
 * the serial / batched-GEMM threshold (eight rows):
 *
 * <ul>
 * <li>up to eight rows take the rows GEMV ({@link BatchedDecodeKernels#gemvRows}); each row must equal the lone
 * GEMV's bit for bit (a request's result does not depend on its batch);
 * <li>more rows take the FP16 window and the tiled GEMM ({@link KQuantGemmKernel}); each row must equal the lone GEMV
 * on the same FP16-rounded row up to the float accumulation order;
 * <li>every row lies within the band Q8_1 activation rounding allows around the oracle (as {@link KQuantGemmParityTest}).
 * </ul>
 *
 * The dequant-to-FP16 route (the tiled kernel's fallback) is checked against the oracle too.
 */
@Tag("gpu")
@DisplayName("Packed Q2_K / Q3_K / Q8_0 / Q4_0 MMQ parity")
class PackedMmqTypesParityTest {

	private static final int[] TYPES = { 10, 11, 8, 2 };
	private static final int[] WIDTHS = { 1, 2, 8, 9, 16, 64, 512 };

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

	static Stream<Arguments> typesAndWidths() {
		return Arrays.stream(TYPES).boxed().flatMap(t -> Arrays.stream(WIDTHS).mapToObj(w -> Arguments.of(t, w)));
	}

	@ParameterizedTest(name = "type {0}, W={1}")
	@MethodSource("typesAndWidths")
	@DisplayName("matches the CPU dequantize oracle and the lone GEMV on every shape")
	void matchesOracleAndGemv(int type, int batch) {
		Random rnd = new Random(53L * type + batch);
		for (int[] shape : SHAPES) {
			int rows = shape[0], cols = shape[1];
			byte[] raw = randomBlocks(rnd, type, rows, cols);
			float[] w = LlamaTransformerHandler.dequantize(new GgufReader.QuantizedTensor("w", type,
					(long) rows * cols, raw), rows, cols);
			float[][] x = randomRows(rnd, batch, cols);
			float[] sigma = q8NoiseSigma(w, rows, cols);
			try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, type)) {
				float[][] got = mv.sgemm(a, x);
				for (int b = 0; b < batch; b++) {
					String where = "type " + type + " " + rows + "x" + cols + " W=" + batch + " row " + b;
					float[] oracle = dot(w, x[b], rows, cols);
					if (batch <= 8) {
						assertThat(got[b]).as(where + " vs lone GEMV, bit for bit").containsExactly(mv.sgemv(a, x[b]));
					} else {
						float[] gemv = mv.sgemv(a, fp16(x[b]));
						for (int r = 0; r < rows; r++)
							assertThat(got[b][r]).as(where + " out " + r + " vs GEMV on the FP16 row")
									.isCloseTo(gemv[r], within(Math.max(2e-4f, Math.abs(gemv[r]) * 2e-5f)));
					}
					for (int r = 0; r < rows; r++)
						assertThat(got[b][r]).as(where + " out " + r + " vs oracle").isCloseTo(oracle[r],
								within(Math.max(6f * sigma[r], Q4KMmqParityTest.q8Tol(oracle[r]))));
				}
			}
		}
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 10, 11, 8, 2 })
	@DisplayName("the dequant-to-FP16 route matches the oracle")
	void dequantRouteMatchesOracle(int type) {
		int rows = 384, cols = 768, batch = 24;
		Random rnd = new Random(7L * type);
		byte[] raw = randomBlocks(rnd, type, rows, cols);
		float[] w = LlamaTransformerHandler.dequantize(new GgufReader.QuantizedTensor("w", type, (long) rows * cols,
				raw), rows, cols);
		float[][] x = randomRows(rnd, batch, cols);
		mv.dequantizeBatchedKQuant(true);
		try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, type)) {
			float[][] got = mv.sgemm(a, x);
			for (int b = 0; b < batch; b++) {
				float[] oracle = dot(w, fp16(x[b]), rows, cols);
				for (int r = 0; r < rows; r++)
					assertThat(got[b][r]).as("type " + type + " row " + b + " out " + r)
							.isCloseTo(oracle[r], within(Math.max(2e-2f, Math.abs(oracle[r]) * 5e-3f)));
			}
		} finally {
			mv.dequantizeBatchedKQuant(false);
		}
	}

	// ── helpers ────────────────────────────────────────────────────────────────

	/**
	 * Random packed blocks of {@code type} with fixed finite FP16 scales chosen so the weights lie roughly in [-1, 1]:
	 * Q2_K d = 0.02, dmin = 0.02 (at bytes 80, 82 of 84); Q3_K d = 0.006 (108 of 110); Q8_0 d = 0.007 (0 of 34);
	 * Q4_0 d = 0.1 (0 of 18).
	 */
	static byte[] randomBlocks(Random rnd, int type, int rows, int cols) {
		long n = (long) rows * cols;
		byte[] raw = new byte[Math.toIntExact(GgufReader.rawByteCount(type, n))];
		rnd.nextBytes(raw);
		switch (type) {
		case 10 -> {
			for (int o = 0; o < raw.length; o += 84) {
				putF16(raw, o + 80, 0.02f);
				putF16(raw, o + 82, 0.02f);
			}
		}
		case 11 -> {
			for (int o = 0; o < raw.length; o += 110)
				putF16(raw, o + 108, 0.006f);
		}
		case 8 -> {
			for (int o = 0; o < raw.length; o += 34)
				putF16(raw, o, 0.007f);
		}
		case 2 -> {
			for (int o = 0; o < raw.length; o += 18)
				putF16(raw, o, 0.1f);
		}
		default -> throw new IllegalArgumentException("type " + type);
		}
		return raw;
	}

	private static void putF16(byte[] raw, int off, float v) {
		short h = Float.floatToFloat16(v);
		raw[off] = (byte) h;
		raw[off + 1] = (byte) (h >> 8);
	}

	static float[] fp16(float[] x) {
		float[] h = new float[x.length];
		for (int i = 0; i < x.length; i++)
			h[i] = Float.float16ToFloat(Float.floatToFloat16(x[i]));
		return h;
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

	static float[] dot(float[] w, float[] x, int rows, int cols) {
		float[] y = new float[rows];
		for (int r = 0; r < rows; r++) {
			float s = 0f;
			for (int c = 0; c < cols; c++)
				s += w[r * cols + c] * x[c];
			y[r] = s;
		}
		return y;
	}

	static float[][] randomRows(Random rnd, int batch, int cols) {
		float[][] x = new float[batch][cols];
		for (float[] row : x)
			for (int i = 0; i < cols; i++)
				row[i] = rnd.nextFloat() * 2f - 1f;
		return x;
	}
}
