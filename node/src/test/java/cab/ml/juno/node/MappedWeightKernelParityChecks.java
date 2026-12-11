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

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Every CPU path that reads packed weights gives bit for bit the same output on weights held in native memory (as a
 * mapped model file is) as on the same bytes in a heap array: the 128-bit integer kernels, the float-activation
 * kernels and dequantization (the 32-weight block formats Q4_0, Q4_1, Q5_0 and Q5_1 included), and the float
 * weight-stationary matmuls. The 256-bit integer kernels share the same
 * weight reads and are checked against the 128-bit ones in {@link CpuIntegerWidthParityChecks}.
 *
 * <p>Run in a child JVM by {@link MappedWeightKernelParityTest}. Production weights are never heap segments; mixing
 * heap and native segments, and the weight-stationary kernels' float lanes at the preferred width and Q8_0's bytes in
 * 64-bit lanes, left those shapes in the type profiles and trap counts of the JDK's shared methods, and in the test JVM
 * the 128-bit prefill matmul of later tests then boxed its vectors ({@link CpuKernelVectorEscapeTest} read 0.1 to
 * 0.8 MB per call).
 */
class MappedWeightKernelParityChecks {


	private static final int ROWS = 48;
	private static final int COLS = 512;

	/** The same bytes in a read-only native segment, as a mapped file slice is. */
	private static GgufReader.QuantizedTensor nativeCopy(GgufReader.QuantizedTensor heap) {
		MemorySegment seg = Arena.ofAuto().allocate(heap.data().byteSize());
		seg.copyFrom(heap.data());
		return new GgufReader.QuantizedTensor(heap.name(), heap.type(), heap.nelems(), seg.asReadOnly());
	}

	/** Random packed blocks of {@code type} with finite FP16 scales (F32 and F16: random finite values). */
	private static GgufReader.QuantizedTensor heapTensor(int type, Random rnd) {
		if (type == 8 || type == 12 || type == 13 || type == 14)
			return CpuIntegerKernelsTestSupport.synthetic(type, ROWS, COLS, rnd);
		long n = (long) ROWS * COLS;
		byte[] raw = new byte[(int) GgufReader.rawByteCount(type, n)];
		rnd.nextBytes(raw);
		switch (type) {
		case 0 -> {
			for (int i = 0; i < n; i++)
				putF32(raw, i * 4, (float) rnd.nextGaussian() * 0.05f);
		}
		case 1 -> {
			for (int i = 0; i < n; i++)
				putF16(raw, i * 2, (float) rnd.nextGaussian() * 0.05f);
		}
		case 10 -> { // Q2_K: scales 16, qs 64, d, dmin
			for (int bo = 0; bo < raw.length; bo += 84) {
				putF16(raw, bo + 80, 0.01f);
				putF16(raw, bo + 82, 0.005f);
			}
		}
		case 11 -> { // Q3_K: hmask 32, qs 64, scales 12, d
			for (int bo = 0; bo < raw.length; bo += 110)
				putF16(raw, bo + 108, 0.01f);
		}
		case 2, 3, 6, 7 -> { // Q4_0, Q4_1, Q5_0, Q5_1: d first; Q4_1 and Q5_1 then m
			int bb = GgufLegacyQuantCodec.blockBytes(type);
			for (int bo = 0; bo < raw.length; bo += bb) {
				putF16(raw, bo, (float) rnd.nextGaussian() * 0.01f);
				if (type == 3 || type == 7)
					putF16(raw, bo + 2, (float) rnd.nextGaussian() * 0.05f);
			}
		}
		case 16, 17, 18, 19, 20, 21, 22, 23, 29 -> { // IQ formats: d first; IQ1_M: in its scale words
			int bb = GgufIqQuantCodec.blockBytes(type);
			for (int bo = 0; bo < raw.length; bo += bb)
				GgufIqReference.putScale(type, raw, bo, (float) rnd.nextGaussian() * 0.01f);
		}
		default -> throw new IllegalArgumentException("type " + type);
		}
		return new GgufReader.QuantizedTensor("w", type, n, raw);
	}

	private static void putF16(byte[] raw, int off, float v) {
		short h = Float.floatToFloat16(v);
		raw[off] = (byte) h;
		raw[off + 1] = (byte) (h >> 8);
	}

	private static void putF32(byte[] raw, int off, float v) {
		int b = Float.floatToRawIntBits(v);
		for (int k = 0; k < 4; k++)
			raw[off + k] = (byte) (b >> (8 * k));
	}

	private static float[][] activations(int batch, Random rnd) {
		float[][] x = new float[batch][COLS];
		for (float[] row : x)
			for (int i = 0; i < COLS; i++)
				row[i] = (float) rnd.nextGaussian();
		return x;
	}

	@ParameterizedTest(name = "type {0}")
	@CsvSource({ "8", "12", "13", "14" })
	void integer_kernels_read_native_weights_as_heap_weights(int type) {
		Random rnd = new Random(type);
		GgufReader.QuantizedTensor heap = heapTensor(type, rnd);
		GgufReader.QuantizedTensor nat = nativeCopy(heap);
		float[][] x = activations(5, rnd);

		float[] yh = new float[ROWS], yn = new float[ROWS];
		CpuIntegerKernels.matVecInto(heap, x[0], 0, ROWS, yh, COLS, false);
		CpuIntegerKernels.matVecInto(nat, x[0], 0, ROWS, yn, COLS, false);
		assertThat(yn).as("decode").isEqualTo(yh);

		float[][] bh = new float[5][ROWS], bn = new float[5][ROWS];
		CpuIntegerDecodeBatch.matmulInto(heap, x, bh, 0, ROWS, COLS, false);
		CpuIntegerDecodeBatch.matmulInto(nat, x, bn, 0, ROWS, COLS, false);
		assertThat(bn).as("decode batch").isEqualTo(bh);

		float[][] gh = new float[5][ROWS], gn = new float[5][ROWS];
		CpuIntegerGemm.sgemmInto(heap, x, gh, 0, ROWS, COLS, false);
		CpuIntegerGemm.sgemmInto(nat, x, gn, 0, ROWS, COLS, false);
		assertThat(gn).as("prefill gemm").isEqualTo(gh);
	}

	@ParameterizedTest(name = "type {0}")
	@CsvSource({ "0", "1", "2", "3", "6", "7", "8", "10", "11", "12", "13", "14", "16", "17", "18", "19", "20", "21", "22",
			"23", "29" })
	void float_activation_kernels_and_dequantize_read_native_weights_as_heap_weights(int type) {
		Random rnd = new Random(100 + type);
		GgufReader.QuantizedTensor heap = heapTensor(type, rnd);
		GgufReader.QuantizedTensor nat = nativeCopy(heap);
		float[] x = activations(1, rnd)[0];

		assertThat(LlamaTransformerHandler.matVecFloatActivation(nat, x, 3, ROWS, COLS)).as("matvec")
				.isEqualTo(LlamaTransformerHandler.matVecFloatActivation(heap, x, 3, ROWS, COLS));
		assertThat(LlamaTransformerHandler.dequantize(nat, ROWS, COLS)).as("dequantize")
				.isEqualTo(LlamaTransformerHandler.dequantize(heap, ROWS, COLS));
	}

	@ParameterizedTest(name = "type {0}")
	@CsvSource({ "8", "12", "13" })
	void float_weight_stationary_gemm_reads_native_weights_as_heap_weights(int type) {
		Random rnd = new Random(200 + type);
		GgufReader.QuantizedTensor heap = heapTensor(type, rnd);
		GgufReader.QuantizedTensor nat = nativeCopy(heap);
		float[][] x = activations(4, rnd);
		float[][] yh = new float[4][ROWS], yn = new float[4][ROWS];
		switch (type) {
		case 8 -> {
			LlamaTransformerHandler.sgemmQ8_0WeightStationary(heap.data(), x, yh, 0, ROWS, COLS);
			LlamaTransformerHandler.sgemmQ8_0WeightStationary(nat.data(), x, yn, 0, ROWS, COLS);
		}
		case 12 -> {
			LlamaTransformerHandler.sgemmQ4KWeightStationary(heap.data(), x, yh, 0, ROWS, COLS);
			LlamaTransformerHandler.sgemmQ4KWeightStationary(nat.data(), x, yn, 0, ROWS, COLS);
		}
		default -> {
			LlamaTransformerHandler.sgemmQ5KWeightStationary(heap.data(), x, yh, 0, ROWS, COLS);
			LlamaTransformerHandler.sgemmQ5KWeightStationary(nat.data(), x, yn, 0, ROWS, COLS);
		}
		}
		assertThat(yn).isEqualTo(yh);
	}
}
