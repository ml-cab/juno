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

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.lang.foreign.MemorySegment;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Prints device milliseconds per packed-weight matmul for Q2_K, Q3_K, Q8_0 and Q4_0 next to Q4_K on the same shapes:
 * the GEMV (one activation row, decode) and the tiled GEMM at 64 and 512 rows (prefill). A reading, not a gate.
 */
@Tag("gpu")
@DisplayName("Packed-weight MMQ microbench by type")
class PackedMmqTypesMicrobenchTest {

	/** {rows, cols}: attention Q/O and FFN gate/up of a 4096-wide model. */
	private static final int[][] SHAPES = { { 4096, 4096 }, { 14336, 4096 } };
	private static final int[] TYPES = { 12, 10, 11, 8, 2 };
	private static final String[] NAMES = { "Q4_K", "Q2_K", "Q3_K", "Q8_0", "Q4_0" };
	private static final int ITERS = 20;

	@Test
	@DisplayName("print GEMV and tiled GEMM ms per matmul, each type against Q4_K")
	void printMsPerMatmul() {
		assumeTrue(CudaAvailability.isAvailable(), "No CUDA - skipping");
		assumeTrue(CudaDriverBindings.isAvailable(), "No CUDA driver API - skipping");
		try (GpuContext ctx = GpuContext.init(0)) {
			CudaMatVec mv = new CudaMatVec(ctx);
			Q4KMmqKernel gemv = Q4KMmqKernel.tryLoad();
			KQuantGemmKernel tiled = KQuantGemmKernel.tryLoad();
			assumeTrue(mv.supportsQ4KMmq() && gemv != null && tiled != null, "kernels unavailable");
			System.out.println("type rows cols | GEMV ms (x Q4_K) | GEMM W=64 ms (x Q4_K) | GEMM W=512 ms (x Q4_K)");
			for (int[] s : SHAPES) {
				int rows = s[0], cols = s[1];
				double[] q4k = null;
				for (int t = 0; t < TYPES.length; t++) {
					double[] ms = measure(ctx, gemv, tiled, TYPES[t], rows, cols);
					if (q4k == null)
						q4k = ms;
					System.out.printf("%s %d %d | %.4f (%.2f) | %.3f (%.2f) | %.3f (%.2f)%n", NAMES[t], rows, cols,
							ms[0], ms[0] / q4k[0], ms[1], ms[1] / q4k[1], ms[2], ms[2] / q4k[2]);
				}
			}
			mv.releaseScratch();
		}
	}

	private static double[] measure(GpuContext ctx, Q4KMmqKernel gemv, KQuantGemmKernel tiled, int type, int rows,
			int cols) {
		Random rnd = new Random(rows + 31L * type);
		byte[] raw = type == 12 ? randomQ4K(rnd, rows, cols) : PackedMmqTypesParityTest.randomBlocks(rnd, type, rows,
				cols);
		int maxW = 512;
		try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, raw, rows, cols, type);
				ResidentChain chain = ResidentChain.open(ctx)) {
			ResidentActivation in = chain.allocate(maxW, cols);
			ResidentActivation out = chain.allocate(maxW, rows);
			MemorySegment dQ8 = chain.allocateScratch(KQuantGemmKernel.q8Bytes(maxW, cols));
			in.upload(PackedMmqTypesParityTest.randomRows(rnd, maxW, cols));
			synchronized (ctx.cublasSerializationLock()) {
				gemv.quantizeX(in.devicePointer(), dQ8, Math.multiplyExact(maxW, cols), chain.stream());
				double g = time(chain, () -> gemv.launchPacked(a.devicePointer(), dQ8, out.devicePointer(), rows, cols,
						type, chain.stream()));
				double t64 = time(chain, () -> tiled.launch(a, dQ8, out.devicePointer(), 64, rows, chain.stream()));
				double t512 = time(chain, () -> tiled.launch(a, dQ8, out.devicePointer(), 512, rows, chain.stream()));
				return new double[] { g, t64, t512 };
			}
		}
	}

	private static double time(ResidentChain chain, Runnable body) {
		for (int i = 0; i < 3; i++)
			body.run();
		chain.sync();
		long t0 = System.nanoTime();
		for (int i = 0; i < ITERS; i++)
			body.run();
		chain.sync();
		return (System.nanoTime() - t0) / 1e6 / ITERS;
	}

	/** Random Q4_K super-blocks (144 bytes, d and dmin first) with small finite FP16 scales. */
	private static byte[] randomQ4K(Random rnd, int rows, int cols) {
		byte[] raw = new byte[rows * (cols / 256) * 144];
		rnd.nextBytes(raw);
		short h = Float.floatToFloat16(0.01f);
		for (int o = 0; o < raw.length; o += 144) {
			raw[o] = raw[o + 2] = (byte) h;
			raw[o + 1] = raw[o + 3] = (byte) (h >> 8);
		}
		return raw;
	}
}
