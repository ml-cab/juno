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

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * The native CPU matmul for Q4_K, Q5_K, Q6_K and Q8_0 weights, at every batch width: the level above the Java integer kernels
 * ({@link CpuIntegerKernels}, {@link CpuIntegerGemm}), which run wherever this one does not.
 *
 * <p>The library is built from {@code src/main/native} and carried in the jar for Linux on x86-64. It has two levels:
 * {@link Level#VNNI} takes 32 products of an unsigned weight byte and a signed activation byte into 32-bit sums in one
 * instruction; {@link Level#AVX2} takes three. {@code -Djuno.cpu.nativeKernels=auto|off|avx2|vnni} chooses. By default
 * ({@code auto}) the best level the CPU has runs, and none where the library does not load, or where
 * {@code -Djuno.cpu.integerWidth} asks for one of the Java kernels. A level named explicitly fails at first use if it
 * cannot run here.
 *
 * <p>Activations are quantized as the Java kernels quantize them, so the integer sums are the same and results differ
 * by float rounding only. A row's result is the same bits in every batch, row range and task split, and over heap or
 * native weights: one function serves single decode, decode batches and prefill. Calls are critical downcalls: they
 * read and write Java arrays in place and hold off a garbage collection while they run, so a task takes few rows.
 */
final class CpuNativeKernels {

	enum Level {
		OFF, AVX2, VNNI
	}

	static final String PROPERTY = "juno.cpu.nativeKernels";

	/** {@code juno_cpu_abi()} of the library this class calls. */
	private static final int ABI = 1;

	/** Products per task at most, past the least of eight rows: about a millisecond on one thread. */
	private static final int TASK_PRODUCTS = 1 << 23;

	/** Why the library is not loaded; {@code null} when it is. */
	private static final String UNAVAILABLE;
	private static final MethodHandle QUANTIZE;
	private static final MethodHandle ROWS_AVX2;
	private static final MethodHandle ROWS_VNNI;

	/** The best level this CPU runs, {@link Level#OFF} without the library. */
	static final Level BEST;

	/** The level the kernels run at in this JVM. */
	static final Level LEVEL;

	static {
		String why = null;
		MethodHandle[] h = new MethodHandle[3];
		Level best = Level.OFF;
		try {
			SymbolLookup lib = load();
			Linker linker = Linker.nativeLinker();
			FunctionDescriptor number = FunctionDescriptor.of(ValueLayout.JAVA_INT);
			int abi = (int) linker.downcallHandle(lib.findOrThrow("juno_cpu_abi"), number).invokeExact();
			if (abi != ABI)
				throw new IllegalStateException("library version " + abi + ", expected " + ABI);
			best = Level.values()[(int) linker.downcallHandle(lib.findOrThrow("juno_cpu_level"), number).invokeExact()];
			Linker.Option heap = Linker.Option.critical(true);
			var p = ValueLayout.ADDRESS;
			var n = ValueLayout.JAVA_LONG;
			h[0] = linker.downcallHandle(lib.findOrThrow("juno_quantize"), FunctionDescriptor.ofVoid(p, n, p, p, p, p), heap);
			FunctionDescriptor rows = FunctionDescriptor.ofVoid(ValueLayout.JAVA_INT, p, n, n, n, n, p, p, p, n, p, n);
			h[1] = linker.downcallHandle(lib.findOrThrow("juno_rows_avx2"), rows, heap);
			h[2] = linker.downcallHandle(lib.findOrThrow("juno_rows_vnni"), rows, heap);
			if (best == Level.OFF)
				why = "the CPU has no AVX2, FMA and F16C";
		} catch (Throwable t) {
			// whatever stopped it, the Java kernels run; the startup line and an explicit setting report it
			best = Level.OFF;
			why = t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
		}
		UNAVAILABLE = why;
		QUANTIZE = h[0];
		ROWS_AVX2 = h[1];
		ROWS_VNNI = h[2];
		BEST = best;
		LEVEL = select(System.getProperty(PROPERTY), System.getProperty(CpuIntegerWidth.PROPERTY), best, why);
	}

	private CpuNativeKernels() {
	}

	/**
	 * The level for a setting ({@code null}, blank or {@code auto} for none) on a CPU whose best level is {@code best}.
	 *
	 * @param width the {@code juno.cpu.integerWidth} setting: a forced width names a Java kernel, so {@code auto} is off
	 * @throws IllegalArgumentException for an unknown setting, or a level this process cannot run
	 */
	static Level select(String setting, String width, Level best, String unavailable) {
		String s = setting == null ? "" : setting.trim().toLowerCase(java.util.Locale.ROOT);
		boolean javaWidth = width != null && !width.isBlank() && !width.trim().equalsIgnoreCase("auto");
		Level level = switch (s) {
		case "", "auto" -> javaWidth ? Level.OFF : best;
		case "off" -> Level.OFF;
		case "avx2" -> Level.AVX2;
		case "vnni" -> Level.VNNI;
		default -> throw new IllegalArgumentException(
				"-D" + PROPERTY + " must be auto, off, avx2 or vnni, got '" + setting + "'");
		};
		if (level.compareTo(best) > 0)
			throw new IllegalArgumentException("-D" + PROPERTY + "=" + s + " cannot run here: "
					+ (unavailable != null ? unavailable : "the CPU has no AVX-VNNI"));
		return level;
	}

	/** The library from the jar. A mapped library needs no name, so the extracted file is deleted at once. */
	private static SymbolLookup load() throws IOException {
		String os = System.getProperty("os.name", "");
		String arch = System.getProperty("os.arch", "");
		if (!os.equals("Linux") || !(arch.equals("amd64") || arch.equals("x86_64")))
			throw new UnsupportedOperationException("no library for " + os + " " + arch);
		try (InputStream in = CpuNativeKernels.class.getResourceAsStream("linux-x86_64/libjuno_cpu.so")) {
			if (in == null)
				throw new IOException("the library is not in the jar");
			Path file = Files.createTempFile("juno-cpu", ".so");
			try {
				Files.copy(in, file, StandardCopyOption.REPLACE_EXISTING);
				return SymbolLookup.libraryLookup(file, Arena.global());
			} finally {
				Files.deleteIfExists(file);
			}
		}
	}

	/** True when a CPU matmul over {@code ggmlType} at width {@code cols}, whole blocks to a row, runs here in this JVM. */
	static boolean runs(int ggmlType, int cols) {
		return LEVEL != Level.OFF && CpuKernelSelection.integerFormat(ggmlType) && cols % (ggmlType == 8 ? 32 : 256) == 0;
	}

	/** For the startup line: the level, or why there is none. */
	static String summary() {
		return switch (LEVEL) {
		case VNNI -> "native AVX-VNNI kernels";
		case AVX2 -> "native AVX2 kernels";
		case OFF -> "no native kernels (" + (UNAVAILABLE != null ? UNAVAILABLE : "off by setting") + ")";
		};
	}

	/** {@code y[r - rowStart] = dot(A[r], x)} for {@code r} in {@code [rowStart, rowEnd)}. */
	static void matVecInto(GgufReader.QuantizedTensor A, float[] x, int rowStart, int rowEnd, float[] y, int cols) {
		matmulInto(A, new float[][] { x }, new float[][] { y }, rowStart, rowEnd, cols, LEVEL);
	}

	/** {@code Y[b][r - rowStart] = dot(A[r], X[b])} for {@code r} in {@code [rowStart, rowEnd)} and every {@code b}. */
	static void matmulInto(GgufReader.QuantizedTensor A, float[][] X, float[][] Y, int rowStart, int rowEnd, int cols) {
		matmulInto(A, X, Y, rowStart, rowEnd, cols, LEVEL);
	}

	/** The same at a given level, for tests that compare the levels. */
	static void matmulInto(GgufReader.QuantizedTensor A, float[][] X, float[][] Y, int rowStart, int rowEnd, int cols,
			Level level) {
		final int type = A.type();
		final int group = type == 8 ? 32 : 256;
		if (!CpuKernelSelection.integerFormat(type) || cols % group != 0)
			throw new IllegalArgumentException("no native matmul for GGUF tensor type " + type + " at cols=" + cols);
		final int batch = X.length;
		final int rows = rowEnd - rowStart;
		if (batch == 0 || rows <= 0)
			return;
		final MemorySegment w = A.data();
		final long rowBytes = cols / group * switch (type) {
		case 8 -> 34L;
		case 12 -> 144L;
		case 13 -> 176L;
		default -> 210L;
		};
		final Activations act = Activations.take(batch, cols);
		try {
			if (batch == 1)
				act.quantize(X[0], 0, cols);
			else
				CpuThreads.forEach(batch, b -> act.quantize(X[b], b, cols));
			final int perTask = (int) Math.clamp(Math.min(TASK_PRODUCTS / ((long) cols * batch), rows / (4L * CpuThreads.threads())),
					8, 64);
			final int tasks = (rows + perTask - 1) / perTask;
			CpuThreads.forEach(tasks, t -> {
				int from = t * perTask;
				int n = Math.min(rows, from + perTask) - from;
				if (batch == 1) {
					call(level, type, w, (rowStart + from) * rowBytes, rowBytes, cols, n, act, 1, Y[0], from);
					return;
				}
				float[] out = OUT.poll();
				if (out == null || out.length < n * batch)
					out = new float[perTask * batch];
				call(level, type, w, (rowStart + from) * rowBytes, rowBytes, cols, n, act, batch, out, 0);
				for (int b = 0; b < batch; b++) {
					float[] y = Y[b];
					for (int r = 0; r < n; r++)
						y[from + r] = out[r * batch + b];
				}
				OUT.offer(out);
			});
		} finally {
			act.release();
		}
	}

	/** One task: {@code n} rows from byte {@code at} of the weights, written to {@code out} from {@code outFrom}. The native code checks no bounds. */
	private static void call(Level level, int type, MemorySegment w, long at, long rowBytes, long cols, long n,
			Activations act, long batch, float[] out, long outFrom) {
		java.util.Objects.checkFromIndexSize(at, n * rowBytes, w.byteSize());
		java.util.Objects.checkFromIndexSize(outFrom, n * batch, (long) out.length);
		MemorySegment sum = type == 14 ? act.sum16 : act.sum;
		MemorySegment y = MemorySegment.ofArray(out);
		try {
			// each handle a constant at its call, so the JIT compiles the call in place
			if (level == Level.VNNI)
				ROWS_VNNI.invokeExact(type, w, at, rowBytes, cols, n, act.q, act.d, sum, batch, y, outFrom);
			else
				ROWS_AVX2.invokeExact(type, w, at, rowBytes, cols, n, act.q, act.d, sum, batch, y, outFrom);
		} catch (Throwable e) {
			throw new IllegalStateException("native matmul", e);
		}
	}

	/** Output of one task, rows of batch values; reused. */
	private static final ConcurrentLinkedQueue<float[]> OUT = new ConcurrentLinkedQueue<>();

	/** The activation rows of one call, one after the other; grown, never shrunk, and reused. */
	private static final class Activations {

		private static final ConcurrentLinkedQueue<Activations> FREE = new ConcurrentLinkedQueue<>();

		MemorySegment q = MemorySegment.ofArray(new byte[0]);
		MemorySegment d = MemorySegment.ofArray(new float[0]);
		MemorySegment sum = MemorySegment.ofArray(new int[0]);
		MemorySegment sum16 = MemorySegment.ofArray(new int[0]);

		static Activations take(int batch, int cols) {
			Activations a = FREE.poll();
			if (a == null)
				a = new Activations();
			int n = Math.multiplyExact(batch, cols);
			if (a.q.byteSize() < n) {
				a.q = MemorySegment.ofArray(new byte[n]);
				a.d = MemorySegment.ofArray(new float[n / 32]);
				a.sum = MemorySegment.ofArray(new int[n / 32]);
				a.sum16 = MemorySegment.ofArray(new int[n / 16]);
			}
			return a;
		}

		void quantize(float[] x, int b, int cols) {
			java.util.Objects.checkFromIndexSize(0, cols, x.length);
			try {
				QUANTIZE.invokeExact(MemorySegment.ofArray(x), (long) cols, q.asSlice((long) b * cols),
						d.asSlice((long) b * cols / 8), sum.asSlice((long) b * cols / 8),
						sum16.asSlice((long) b * cols / 4));
			} catch (Throwable e) {
				throw new IllegalStateException("native quantize", e);
			}
		}

		void release() {
			FREE.offer(this);
		}
	}
}
