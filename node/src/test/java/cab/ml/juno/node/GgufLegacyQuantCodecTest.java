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

import java.lang.foreign.MemorySegment;
import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The CPU matrix-vector product and the GPU upload's dequantization of Q4_0, Q4_1, Q5_0 and Q5_1 weights agree with
 * the decoder, whose values {@code GgufReaderTest} pins to the published formulas.
 */
class GgufLegacyQuantCodecTest {

	private static final int ROWS = 9;
	private static final int COLS = 96; // three blocks per row

	private static GgufReader.QuantizedTensor tensor(int type, int rows, int cols, Random rnd) {
		int bb = GgufLegacyQuantCodec.blockBytes(type);
		byte[] raw = new byte[rows * cols / 32 * bb];
		rnd.nextBytes(raw);
		for (int bo = 0; bo < raw.length; bo += bb) {
			putF16(raw, bo, (float) rnd.nextGaussian() * 0.02f);
			if (type == 3 || type == 7)
				putF16(raw, bo + 2, (float) rnd.nextGaussian() * 0.1f);
		}
		return new GgufReader.QuantizedTensor("w", type, (long) rows * cols, raw);
	}

	private static void putF16(byte[] raw, int off, float v) {
		short h = Float.floatToFloat16(v);
		raw[off] = (byte) h;
		raw[off + 1] = (byte) (h >> 8);
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 2, 3, 6, 7 })
	void matVecIsTheColumnOrderDotOfTheDecodedRows(int type) {
		Random rnd = new Random(type);
		GgufReader.QuantizedTensor w = tensor(type, ROWS, COLS, rnd);
		float[] x = new float[COLS];
		for (int c = 0; c < COLS; c++)
			x[c] = (float) rnd.nextGaussian();
		float[] decoded = GgufLegacyQuantCodec.decode(w.data(), type, w.nelems());

		float[] y = LlamaTransformerHandler.matVecFloatActivation(w, x, 2, 7, COLS);
		assertThat(y).hasSize(5);
		for (int r = 2; r < 7; r++) {
			float acc = 0f;
			for (int c = 0; c < COLS; c++)
				acc += decoded[r * COLS + c] * x[c];
			assertThat(y[r - 2]).as("row %d", r).isEqualTo(acc);
		}
		assertThat(LlamaTransformerHandler.matVec(w, x, ROWS, COLS)).as("all rows, through the handler's dispatch")
				.containsExactly(GgufLegacyQuantCodec.matVec(w.data(), type, x, 0, ROWS, COLS));
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 2, 3, 6, 7 })
	void uploadDequantizationIsTheDecoder(int type) {
		GgufReader.QuantizedTensor w = tensor(type, ROWS, COLS, new Random(10 + type));
		assertThat(LlamaTransformerHandler.dequantize(w, ROWS, COLS))
				.isEqualTo(GgufLegacyQuantCodec.decode(w.data(), type, w.nelems()));
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 2, 3, 6, 7 })
	void decodeSpansSeveralRowCopies(int type) {
		// More blocks than one row copy holds: the chunks must join without a gap or an overlap.
		int rows = 300, cols = 512; // 4800 blocks
		GgufReader.QuantizedTensor w = tensor(type, rows, cols, new Random(20 + type));
		float[] whole = GgufLegacyQuantCodec.decode(w.data(), type, w.nelems());
		int bb = GgufLegacyQuantCodec.blockBytes(type);
		long rowBytes = (long) cols / 32 * bb;
		for (int r : new int[] { 0, 255, 256, 299 }) {
			float[] one = GgufLegacyQuantCodec.decode(w.data().asSlice(r * rowBytes, rowBytes), type, cols);
			for (int c = 0; c < cols; c++)
				assertThat(whole[r * cols + c]).as("row %d col %d", r, c).isEqualTo(one[c]);
		}
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 2, 3, 6, 7 })
	void refusesShapesThatAreNotWholeBlocks(int type) {
		MemorySegment w = MemorySegment.ofArray(new byte[1024]);
		assertThatThrownBy(() -> GgufLegacyQuantCodec.decode(w, type, 48)).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("type " + type).hasMessageContaining("multiple of 32");
		assertThatThrownBy(() -> GgufLegacyQuantCodec.matVec(w, type, new float[40], 0, 1, 40))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("multiple of 32");
		assertThatThrownBy(() -> GgufLegacyQuantCodec.decode(MemorySegment.ofArray(new byte[10]), type, 32))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("bytes");
	}

	@ParameterizedTest(name = "type {0}")
	@ValueSource(ints = { 2, 3, 6, 7 })
	void trainingTransposeIsTheSumOfTheDecodedRows(int type) {
		// LoRA training's backward product A^T v reads each row once through the codec (no per-column fallback); its
		// per-thread partial sums change only the order of the float additions.
		int rows = 37, cols = 96;
		Random rnd = new Random(30 + type);
		GgufReader.QuantizedTensor w = tensor(type, rows, cols, rnd);
		float[] v = new float[rows];
		for (int r = 0; r < rows; r++)
			v[r] = (float) rnd.nextGaussian();
		v[5] = 0f; // skipped rows contribute nothing
		float[] decoded = GgufLegacyQuantCodec.decode(w.data(), type, w.nelems());

		float[] y = LoraTrainableHandler.transposedMatVec(w, v, rows, cols);
		assertThat(y).hasSize(cols);
		for (int c = 0; c < cols; c++) {
			double sum = 0, magnitude = 0;
			for (int r = 0; r < rows; r++) {
				sum += (double) decoded[r * cols + c] * v[r];
				magnitude += Math.abs((double) decoded[r * cols + c] * v[r]);
			}
			assertThat((double) y[c]).as("column %d", c).isCloseTo(sum, org.assertj.core.api.Assertions.within(1e-5 * magnitude + 1e-30));
		}
	}
}
