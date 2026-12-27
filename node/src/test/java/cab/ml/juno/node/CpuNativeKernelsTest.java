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
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assumptions.assumeThat;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.EnumSource.Mode;

import cab.ml.juno.node.CpuNativeKernels.Level;

/**
 * The native CPU kernels ({@link CpuNativeKernels}): which level runs, agreement with the Java integer kernels, and
 * results that do not depend on the batch, the row range or where the weights are held.
 */
class CpuNativeKernelsTest {

	/** Q8_0, Q4_K, Q5_K, Q6_K. */
	private static final int[] TYPES = { 8, 12, 13, 14 };

	@Test
	void autoTakesTheBestLevelAndAForcedJavaWidthTurnsItOff() {
		for (Level best : Level.values())
			for (String auto : new String[] { null, "", " AUTO " }) {
				assertThat(CpuNativeKernels.select(auto, null, best, null)).isEqualTo(best);
				assertThat(CpuNativeKernels.select(auto, "auto", best, null)).isEqualTo(best);
				assertThat(CpuNativeKernels.select(auto, "128", best, null)).isEqualTo(Level.OFF);
				assertThat(CpuNativeKernels.select("off", null, best, null)).isEqualTo(Level.OFF);
			}
		assertThat(CpuNativeKernels.select("avx2", "256", Level.VNNI, null)).isEqualTo(Level.AVX2);
	}

	@Test
	void aLevelThatCannotRunAndAnUnknownOneFailClosed() {
		assertThatThrownBy(() -> CpuNativeKernels.select("vnni", null, Level.AVX2, null))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining(CpuNativeKernels.PROPERTY)
				.hasMessageContaining("AVX-VNNI");
		assertThatThrownBy(() -> CpuNativeKernels.select("avx2", null, Level.OFF, "no library for Mac OS X aarch64"))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("no library for Mac OS X aarch64");
		assertThatThrownBy(() -> CpuNativeKernels.select("sse", null, Level.VNNI, null))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("sse");
	}

	@Test
	void theLibraryLoadsOnLinuxX86() {
		assumeThat(System.getProperty("os.name")).isEqualTo("Linux");
		assumeThat(System.getProperty("os.arch")).isEqualTo("amd64");
		// a CPU without AVX2 is the one accepted reason
		if (CpuNativeKernels.BEST == Level.OFF)
			assertThatThrownBy(() -> CpuNativeKernels.select("avx2", null, Level.OFF, null)).isNotNull();
		assertThat(CpuNativeKernels.summary()).doesNotContain("no library", "jar", "version");
	}

	@ParameterizedTest
	@EnumSource(value = Level.class, names = "OFF", mode = Mode.EXCLUDE)
	void agreesWithTheJavaKernelsToFloatRounding(Level level) {
		assumeThat(CpuNativeKernels.BEST).isGreaterThanOrEqualTo(level);
		Random rnd = new Random(103);
		for (int type : TYPES)
			for (int cols : new int[] { 256, 1024, 2304, type == 8 ? 96 : 512 })
				assertAgrees(type, cols, rnd, level);
	}

	private static void assertAgrees(int type, int cols, Random rnd, Level level) {
			int rows = 37;
			GgufReader.QuantizedTensor w = CpuIntegerKernelsTestSupport.synthetic(type, rows, cols, rnd);
			float[][] X = activations(5, cols, rnd);
			float[][] got = run(w, X, 0, rows, cols, level);
			for (int b = 0; b < X.length; b++) {
				float[] want = new float[rows];
				CpuIntegerKernels.matVecInto(w, X[b], 0, rows, want, cols, false);
				float max = 0f;
				for (float v : want)
					max = Math.max(max, Math.abs(v));
				for (int r = 0; r < rows; r++)
					assertThat(got[b][r]).as("type %d, cols %d, activation %d, row %d", type, cols, b, r)
							.isCloseTo(want[r], org.assertj.core.data.Offset.offset(1e-5f * max));
			}
	}

	/** The largest weights against the largest activations: the widest sums the 16-bit form can meet. */
	@ParameterizedTest
	@EnumSource(value = Level.class, names = "OFF", mode = Mode.EXCLUDE)
	void theLargestProductsDoNotSaturate(Level level) {
		assumeThat(CpuNativeKernels.BEST).isGreaterThanOrEqualTo(level);
		int cols = 512;
		for (int type : TYPES)
			for (int fill : new int[] { 0xFF, 0x80, 0x7F, 0x00 })
				for (float v : new float[] { 3f, -3f }) {
					byte[] raw = CpuIntegerKernelsTestSupport.synthetic(type, 1, cols, new Random(1)).bytes();
					int block = raw.length / (type == 8 ? 16 : 2);
					int from = type == 8 ? 2 : type == 14 ? 0 : 16;
					int to = type == 14 ? 192 : block;
					for (int b = 0; b < raw.length; b += block)
						Arrays.fill(raw, b + from, b + to, (byte) fill);
					GgufReader.QuantizedTensor w = new GgufReader.QuantizedTensor("w", type, cols, raw);
					float[] x = new float[cols];
					Arrays.fill(x, v);
					float[] want = new float[1];
					CpuIntegerKernels.matVecInto(w, x, 0, 1, want, cols, false);
					assertThat(run(w, new float[][] { x }, 0, 1, cols, level)[0][0]).as("type %d, weights %x, x %s", type, fill, v)
							.isCloseTo(want[0], org.assertj.core.data.Offset.offset(1e-4f * Math.max(1f, Math.abs(want[0]))));
				}
	}

	@ParameterizedTest
	@EnumSource(value = Level.class, names = "OFF", mode = Mode.EXCLUDE)
	void aRowsBitsDependOnNothingAroundIt(Level level) {
		assumeThat(CpuNativeKernels.BEST).isGreaterThanOrEqualTo(level);
		for (int type : TYPES)
			assertRowsBitsStandAlone(type, level);
	}

	private static void assertRowsBitsStandAlone(int type, Level level) {
		Random rnd = new Random(7);
		int rows = 150;
		int cols = 1024;
		GgufReader.QuantizedTensor heap = CpuIntegerKernelsTestSupport.synthetic(type, rows, cols, rnd);
		MemorySegment seg = Arena.ofAuto().allocate(heap.data().byteSize(), 64).copyFrom(heap.data());
		GgufReader.QuantizedTensor mapped = new GgufReader.QuantizedTensor("w", type, heap.nelems(), seg.asReadOnly());
		float[][] X = activations(9, cols, rnd);
		float[][] alone = new float[X.length][];
		for (int b = 0; b < X.length; b++)
			alone[b] = run(heap, new float[][] { X[b] }, 0, rows, cols, level)[0];
		for (int batch = 1; batch <= X.length; batch++) {
			float[][] some = Arrays.copyOf(X, batch);
			for (GgufReader.QuantizedTensor w : new GgufReader.QuantizedTensor[] { heap, mapped }) {
				assertThat(run(w, some, 0, rows, cols, level)).as("batch %d", batch).isDeepEqualTo(Arrays.copyOf(alone, batch));
				float[][] part = run(w, some, 13, 90, cols, level);
				for (int b = 0; b < batch; b++)
					assertThat(part[b]).as("rows 13 to 90, batch %d", batch).isEqualTo(Arrays.copyOfRange(alone[b], 13, 90));
			}
		}
		// calls at once share the pool, not their buffers
		IntStream.range(0, 32).parallel().forEach(i -> assertThat(run(heap, X, 0, rows, cols, level)).isDeepEqualTo(alone));
	}

	@Test
	void aNanReachesTheOutputAndBadBoundsAreRefused() {
		assumeThat(CpuNativeKernels.BEST).isNotEqualTo(Level.OFF);
		for (int type : TYPES)
			assertNanAndBounds(CpuIntegerKernelsTestSupport.synthetic(type, 8, 256, new Random(3)));
	}

	private static void assertNanAndBounds(GgufReader.QuantizedTensor w) {
		float[] x = new float[256];
		Arrays.fill(x, 1f);
		for (int at : new int[] { 0, 37, 255 }) {
			float[] bad = x.clone();
			bad[at] = Float.NaN;
			assertThat(run(w, new float[][] { bad }, 0, 8, 256, Level.AVX2)[0]).containsOnly(Float.NaN);
		}
		float[][] one = { x };
		assertThatThrownBy(() -> run(w, one, 0, 9, 256, Level.AVX2)).isInstanceOf(IndexOutOfBoundsException.class);
		assertThatThrownBy(() -> run(w, new float[][] { new float[100] }, 0, 8, 256, Level.AVX2))
				.isInstanceOf(IndexOutOfBoundsException.class);
		assertThatThrownBy(() -> CpuNativeKernels.matmulInto(w, one, new float[1][7], 0, 8, 256, Level.AVX2))
				.isInstanceOf(IndexOutOfBoundsException.class);
	}

	/** A row shorter than a K-quant block, as some fixtures have, keeps the Java kernels. */
	@Test
	void aRowThatIsNotWholeBlocksIsLeftToTheJavaKernels() {
		for (int type : new int[] { 12, 13, 14 })
			assertThat(CpuNativeKernels.runs(type, 128)).isFalse();
		assertThat(CpuNativeKernels.runs(8, 48)).isFalse();
		assertThat(CpuNativeKernels.runs(12, 512)).isEqualTo(CpuNativeKernels.LEVEL != Level.OFF);
		assertThat(CpuNativeKernels.runs(0, 512)).isFalse();
	}

	/** The three entry points of the CPU matmul reach it: their results are its bits, not the Java kernels'. */
	@Test
	void theCpuEntryPointsRunIt() {
		assumeThat(CpuNativeKernels.LEVEL).isNotEqualTo(Level.OFF);
		Random rnd = new Random(11);
		for (int type : TYPES)
			assertEntryPoints(type, rnd);
	}

	private static void assertEntryPoints(int type, Random rnd) {
		GgufReader.QuantizedTensor w = CpuIntegerKernelsTestSupport.synthetic(type, 64, 1024, rnd);
		float[][] X = activations(3, 1024, rnd);
		float[][] want = run(w, X, 0, 64, 1024, CpuNativeKernels.LEVEL);
		float[][] prefill = new float[3][64];
		CpuIntegerGemm.sgemmInto(w, X, prefill, 0, 64, 1024);
		assertThat(prefill).isDeepEqualTo(want);
		float[][] decodeBatch = new float[3][64];
		CpuIntegerDecodeBatch.matmulInto(w, X, decodeBatch, 0, 64, 1024);
		assertThat(decodeBatch).isDeepEqualTo(want);
		float[] decode = new float[64];
		CpuIntegerKernels.matVecInto(w, X[0], 0, 64, decode, 1024);
		assertThat(decode).isEqualTo(want[0]);
		float[] java = new float[64];
		CpuIntegerKernels.matVecInto(w, X[0], 0, 64, java, 1024, false);
		assertThat(java).isNotEqualTo(want[0]);
	}

	private static float[][] run(GgufReader.QuantizedTensor w, float[][] X, int from, int to, int cols, Level level) {
		float[][] Y = new float[X.length][to - from];
		CpuNativeKernels.matmulInto(w, X, Y, from, to, cols, level);
		return Y;
	}

	private static float[][] activations(int n, int cols, Random rnd) {
		float[][] X = new float[n][cols];
		for (float[] x : X)
			for (int i = 0; i < cols; i++)
				x[i] = (float) rnd.nextGaussian();
		return X;
	}
}
