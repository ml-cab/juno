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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Milliseconds per packed-weight matmul on CUDA, every type against Q4_K on the same shapes, in one process:
 *
 * <ul>
 * <li>{@code gemv}: one activation row, the decode GEMV ({@link Q4KMmqKernel});
 * <li>{@code rows8}: eight rows, the decode batch's rows GEMV ({@link BatchedDecodeKernels});
 * <li>{@code gemm64}, {@code gemm512}: 64 and 512 rows, the tiled GEMM of prefill ({@link KQuantGemmKernel}).
 * </ul>
 *
 * For each shape and mode the types are timed in rounds, the order rotated by one type each round and started at
 * {@code --rotation}, so no type always runs first or after the same neighbour. A reading is a run of launches on one
 * stream long enough to take about {@code --target-ms}, divided by its launch count. Before the first reading the
 * first type's 512-row GEMM runs for {@code --warmup-ms}, so an idle GPU has raised its clocks. Prints one JSON line
 * per shape,
 * mode and type: the median and every round's milliseconds, and the matrix's device bytes. Weights and activations
 * are seeded random values with finite scales; the kernels' time does not depend on the values.
 *
 * <p>With {@code --route-widths}, it times instead the two routes a batched packed matmul can take from the FP16 window
 * the prefill paths hold, at each width: {@code tiled} (Q8_1 packing of the window and the tiled GEMM) and
 * {@code dequant} (the weights dequantized to FP16 and the FP16 GEMM), alternating which goes first each round. One
 * JSON line per shape, type, width and route ({@code "mode":"route"}): where the tiled kernel stops paying, if it
 * does.
 *
 * <p>Run via {@code juno-test-kit/scripts/bench/mmq-microbench.sh}, which runs it in several processes and scores the
 * ratios to Q4_K.
 */
public final class PackedMmqMicrobench {

	static final String MODES = "gemv,rows8,gemm64,gemm512";

	private PackedMmqMicrobench() {
	}

	public static void main(String[] args) {
		List<int[]> shapes = parseShapes("4096x4096,14336x4096,4096x14336");
		List<MmqLayout> types = parseTypes("Q4_K,Q2_K,Q3_K,Q8_0,Q4_0,IQ4_NL");
		int rotation = 0, rounds = 5;
		double targetMs = 30, warmupMs = 3000;
		int[] routeWidths = null;
		for (int i = 0; i < args.length; i++) {
			switch (args[i]) {
			case "--shapes" -> shapes = parseShapes(args[++i]);
			case "--types" -> types = parseTypes(args[++i]);
			case "--rotation" -> rotation = Integer.parseInt(args[++i]);
			case "--rounds" -> rounds = Integer.parseInt(args[++i]);
			case "--target-ms" -> targetMs = Double.parseDouble(args[++i]);
			case "--warmup-ms" -> warmupMs = Double.parseDouble(args[++i]);
			case "--route-widths" -> routeWidths = Arrays.stream(args[++i].split(",")).mapToInt(Integer::parseInt).toArray();
			default -> throw new IllegalArgumentException("unknown argument " + args[i]);
			}
		}
		List<String> lines = routeWidths == null ? run(shapes, types, rotation, rounds, targetMs, warmupMs)
				: runRoutes(shapes, types, routeWidths, rotation, rounds, targetMs, warmupMs);
		for (String line : lines)
			System.out.println(line);
	}

	/** The JSON lines {@link #main} prints. */
	static List<String> run(List<int[]> shapes, List<MmqLayout> types, int rotation, int rounds, double targetMs,
			double warmupMs) {
		if (!CudaAvailability.isAvailable() || !CudaDriverBindings.isAvailable())
			throw new IllegalStateException("CUDA is not available");
		List<String> lines = new ArrayList<>();
		try (GpuContext ctx = GpuContext.init(0)) {
			Q4KMmqKernel gemv = require(Q4KMmqKernel.tryLoad(), "packed GEMV");
			BatchedDecodeKernels rowsGemv = require(BatchedDecodeKernels.tryLoad(), "rows GEMV");
			KQuantGemmKernel tiled = require(KQuantGemmKernel.tryLoad(), "tiled GEMM");
			double warmup = warmupMs;
			for (int[] shape : shapes) {
				measureShape(ctx, gemv, rowsGemv, tiled, shape[0], shape[1], types, rotation, rounds, targetMs, warmup,
						lines);
				warmup = 0;
			}
		}
		return lines;
	}

	/** The JSON lines {@link #main} prints with {@code --route-widths}. */
	static List<String> runRoutes(List<int[]> shapes, List<MmqLayout> types, int[] widths, int rotation, int rounds,
			double targetMs, double warmupMs) {
		if (!CudaAvailability.isAvailable() || !CudaDriverBindings.isAvailable())
			throw new IllegalStateException("CUDA is not available");
		for (int w : widths)
			if (w < 1 || w > 512)
				throw new IllegalArgumentException("route widths must be 1..512, got " + w);
		List<String> lines = new ArrayList<>();
		try (GpuContext ctx = GpuContext.init(0)) {
			CudaMatVec mv = new CudaMatVec(ctx);
			Q4KMmqKernel gemv = require(Q4KMmqKernel.tryLoad(), "packed GEMV");
			KQuantGemmKernel tiled = require(KQuantGemmKernel.tryLoad(), "tiled GEMM");
			PrefillWindowKernels window = require(PrefillWindowKernels.tryLoad(), "prefill window");
			double warmup = warmupMs;
			for (int[] shape : shapes) {
				for (MmqLayout type : types) {
					measureRoutes(ctx, mv, gemv, tiled, window, shape[0], shape[1], type, widths, rotation, rounds,
							targetMs, warmup, lines);
					warmup = 0;
				}
			}
			mv.releaseScratch();
		}
		return lines;
	}

	private static void measureRoutes(GpuContext ctx, CudaMatVec mv, Q4KMmqKernel gemv, KQuantGemmKernel tiled,
			PrefillWindowKernels window, int rows, int cols, MmqLayout type, int[] widths, int rotation, int rounds,
			double targetMs, double warmupMs, List<String> lines) {
		int maxW = 512;
		Random rnd = new Random(31L * rows + cols + type.typeId);
		try (DeviceQ4KMatrix a = DeviceQ4KMatrix.upload(ctx, randomBlocks(rnd, type, rows, cols), rows, cols, type.typeId);
				ResidentChain chain = ResidentChain.open(ctx)) {
			ResidentActivation in = chain.allocate(maxW, cols);
			ResidentActivation out = chain.allocate(maxW, rows);
			MemorySegment dXh = chain.allocateScratch((long) maxW * cols * Short.BYTES);
			MemorySegment dW = chain.allocateScratch((long) rows * cols * Short.BYTES);
			MemorySegment dQ8 = chain.allocateScratch(KQuantGemmKernel.q8Bytes(maxW, cols));
			float[][] x = new float[maxW][cols];
			for (float[] row : x)
				for (int i = 0; i < cols; i++)
					row[i] = rnd.nextFloat() * 2f - 1f;
			in.upload(x);
			MemorySegment y = out.devicePointer(), stream = chain.stream();
			DeviceSpanTimer spans = chain.spans();
			synchronized (ctx.cublasSerializationLock()) {
				window.toHalf(in.devicePointer(), dXh, (long) maxW * cols, stream);
				long warmEnd = System.nanoTime() + (long) (warmupMs * 1e6);
				while (System.nanoTime() < warmEnd)
					time(chain, () -> tiled.multiplyHalf(a, dXh, dQ8, y, maxW, rows, stream), 4);
				for (int w : widths) {
					Runnable[] route = {
							() -> tiled.multiplyHalf(a, dXh, dQ8, y, w, rows, stream),
							() -> {
								gemv.launchDequant(a, dW, stream);
								mv.gemmHalfOnStream(dW, rows, cols, dXh, y, rows, w, stream, spans);
							} };
					int[] iters = { calibrate(chain, route[0], targetMs), calibrate(chain, route[1], targetMs) };
					double[][] ms = new double[2][rounds];
					for (int r = 0; r < rounds; r++)
						for (int k = 0; k < 2; k++) {
							int t = (rotation + r + k) & 1;
							ms[t][r] = time(chain, route[t], iters[t]);
						}
					for (int t = 0; t < 2; t++)
						lines.add(json(rows, cols, "route", type,
								"\"width\":" + w + ",\"route\":\"" + (t == 0 ? "tiled" : "dequant") + "\",", rotation, ms[t],
								type.deviceBytes(rows, cols)));
				}
			}
		}
	}

	private static void measureShape(GpuContext ctx, Q4KMmqKernel gemv, BatchedDecodeKernels rowsGemv,
			KQuantGemmKernel tiled, int rows, int cols, List<MmqLayout> types, int rotation, int rounds,
			double targetMs, double warmupMs, List<String> lines) {
		int maxW = 512;
		Random rnd = new Random(31L * rows + cols);
		DeviceQ4KMatrix[] mats = new DeviceQ4KMatrix[types.size()];
		try (ResidentChain chain = ResidentChain.open(ctx)) {
			for (int t = 0; t < mats.length; t++)
				mats[t] = DeviceQ4KMatrix.upload(ctx, randomBlocks(rnd, types.get(t), rows, cols), rows, cols,
						types.get(t).typeId);
			ResidentActivation in = chain.allocate(maxW, cols);
			ResidentActivation out = chain.allocate(maxW, rows);
			MemorySegment dQ8 = chain.allocateScratch(KQuantGemmKernel.q8Bytes(maxW, cols));
			float[][] x = new float[maxW][cols];
			for (float[] row : x)
				for (int i = 0; i < cols; i++)
					row[i] = rnd.nextFloat() * 2f - 1f;
			in.upload(x);
			MemorySegment y = out.devicePointer(), stream = chain.stream();
			synchronized (ctx.cublasSerializationLock()) {
				gemv.quantizeX(in.devicePointer(), dQ8, Math.multiplyExact(maxW, cols), stream);
				long warmEnd = System.nanoTime() + (long) (warmupMs * 1e6);
				while (System.nanoTime() < warmEnd)
					time(chain, () -> tiled.launch(mats[0], dQ8, y, 512, rows, stream), 4);
				for (String mode : MODES.split(",")) {
					Runnable[] launch = new Runnable[mats.length];
					for (int t = 0; t < mats.length; t++) {
						DeviceQ4KMatrix a = mats[t];
						launch[t] = switch (mode) {
						case "gemv" -> () -> gemv.launchPacked(a.devicePointer(), dQ8, y, rows, cols, a.quantType(),
								stream);
						case "rows8" -> () -> rowsGemv.gemvRows(a, dQ8, y, 8, rows, stream);
						case "gemm64" -> () -> tiled.launch(a, dQ8, y, 64, rows, stream);
						default -> () -> tiled.launch(a, dQ8, y, 512, rows, stream);
						};
					}
					int[] iters = new int[mats.length];
					for (int t = 0; t < mats.length; t++)
						iters[t] = calibrate(chain, launch[t], targetMs);
					double[][] ms = new double[mats.length][rounds];
					for (int r = 0; r < rounds; r++)
						for (int k = 0; k < mats.length; k++) {
							int t = Math.floorMod(rotation + r + k, mats.length);
							ms[t][r] = time(chain, launch[t], iters[t]);
						}
					for (int t = 0; t < mats.length; t++)
						lines.add(json(rows, cols, mode, types.get(t), "", rotation, ms[t],
								types.get(t).deviceBytes(rows, cols)));
				}
			}
		} finally {
			for (DeviceQ4KMatrix m : mats)
				if (m != null)
					m.close();
		}
	}

	/** Launches per reading so that one reading takes about {@code targetMs}; at least 5. */
	private static int calibrate(ResidentChain chain, Runnable launch, double targetMs) {
		time(chain, launch, 3);
		double one = time(chain, launch, 5);
		return (int) Math.max(5, Math.min(100_000, Math.ceil(targetMs / Math.max(one, 1e-4))));
	}

	/** Milliseconds per launch over {@code n} back-to-back launches on the chain's stream. */
	private static double time(ResidentChain chain, Runnable launch, int n) {
		chain.sync();
		long t0 = System.nanoTime();
		for (int i = 0; i < n; i++)
			launch.run();
		chain.sync();
		return (System.nanoTime() - t0) / 1e6 / n;
	}

	/** One reading as a JSON line; {@code extra} is empty or comma-terminated fields placed after the type. */
	private static String json(int rows, int cols, String mode, MmqLayout type, String extra, int rotation, double[] ms,
			long deviceBytes) {
		double[] sorted = ms.clone();
		Arrays.sort(sorted);
		StringBuilder rounds = new StringBuilder();
		for (int i = 0; i < ms.length; i++)
			rounds.append(i == 0 ? "" : ",").append(String.format(Locale.ROOT, "%.5f", ms[i]));
		return String.format(Locale.ROOT,
				"{\"shape\":\"%dx%d\",\"mode\":\"%s\",\"type\":\"%s\",%s\"rotation\":%d,\"ms\":%.5f,\"rounds_ms\":[%s],"
						+ "\"device_bytes\":%d}",
				rows, cols, mode, type.name(), extra, rotation, sorted[sorted.length / 2], rounds, deviceBytes);
	}

	/**
	 * Random file blocks of {@code type} with a finite FP16 scale where each format keeps it: Q4_K d and dmin at 0
	 * and 2, Q2_K at 80 and 82, Q3_K at 108, Q5_K at 0 and 2, Q6_K at 208, the 32-weight blocks at 0.
	 */
	static byte[] randomBlocks(Random rnd, MmqLayout type, int rows, int cols) {
		byte[] raw = new byte[Math.toIntExact(type.fileBytes(rows, cols))];
		rnd.nextBytes(raw);
		int[] scales = switch (type) {
		case Q4_K, Q5_K -> new int[] { 0, 2 };
		case Q2_K -> new int[] { 80, 82 };
		case Q3_K -> new int[] { 108 };
		case Q6_K -> new int[] { 208 };
		case Q8_0, Q4_0, IQ4_NL -> new int[] { 0 };
		};
		short h = Float.floatToFloat16(0.01f);
		for (int o = 0; o < raw.length; o += type.fileBlockBytes)
			for (int s : scales) {
				raw[o + s] = (byte) h;
				raw[o + s + 1] = (byte) (h >> 8);
			}
		return raw;
	}

	private static List<int[]> parseShapes(String spec) {
		List<int[]> shapes = new ArrayList<>();
		for (String s : spec.split(",")) {
			String[] p = s.split("x");
			int rows = Integer.parseInt(p[0]), cols = Integer.parseInt(p[1]);
			if (rows <= 0 || cols <= 0 || cols % MmqLayout.SUPER_BLOCK != 0)
				throw new IllegalArgumentException("shape " + s + ": rows x cols, cols a multiple of 256");
			shapes.add(new int[] { rows, cols });
		}
		return shapes;
	}

	private static List<MmqLayout> parseTypes(String spec) {
		List<MmqLayout> types = new ArrayList<>();
		for (String s : spec.split(","))
			types.add(MmqLayout.valueOf(s));
		return types;
	}

	private static <T> T require(T kernel, String what) {
		if (kernel == null)
			throw new IllegalStateException(what + " kernels did not load");
		return kernel;
	}
}
