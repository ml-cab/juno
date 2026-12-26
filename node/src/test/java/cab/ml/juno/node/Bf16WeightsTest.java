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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import cab.ml.juno.lora.LoraAdapterSet;

/** GGUF tensor type 30 (BF16) as weights: decoded and multiplied exactly, by every handler the format can reach. */
@DisplayName("BF16 weights on the CPU")
class Bf16WeightsTest {

	private static final int[] TOKENS = { 7, 301, 42, 5, 128, 9 };

	@Test
	@DisplayName("every value decodes to the float whose upper half it is, far outside the FP16 range too")
	void decodesExactly() {
		float[] values = { 1f, -2f, 0.0078125f, -0f, 0f, 1e30f, -1e-30f, 98304f };
		for (int i = 0; i < values.length; i++)
			values[i] = Float.intBitsToFloat(Float.floatToRawIntBits(values[i]) & 0xFFFF0000);

		assertThat(LlamaTransformerHandler.dequantize(tensor(30, values), 2, 4)).containsExactly(values);
	}

	@Test
	@DisplayName("a product is the F32 matrix's to the last bit, for all rows and for a range of them")
	void multipliesAsF32() {
		int rows = 37, cols = 61;
		Random rnd = new Random(3);
		float[] w = new float[rows * cols], x = new float[cols];
		for (int i = 0; i < w.length; i++)
			w[i] = Float.intBitsToFloat(Float.floatToRawIntBits((float) rnd.nextGaussian()) & 0xFFFF0000);
		for (int i = 0; i < cols; i++)
			x[i] = (float) rnd.nextGaussian();

		assertThat(LlamaTransformerHandler.matVec(tensor(30, w), x, rows, cols))
				.containsExactly(LlamaTransformerHandler.matVec(tensor(0, w), x, rows, cols));
		assertThat(LlamaTransformerHandler.matVec(tensor(30, w), x, 5, 20, cols))
				.containsExactly(LlamaTransformerHandler.matVec(tensor(0, w), x, 5, 20, cols));
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "llama", "phi3", "qwen3" })
	@DisplayName("a BF16 model answers with the logits of the same model in F16")
	void modelMatchesF16(String architecture, @TempDir Path dir) throws Exception {
		float[][] bf16 = logits(SyntheticModel.write(dir, architecture, SyntheticGguf.BF16));
		float[][] f16 = logits(SyntheticModel.write(dir, architecture, SyntheticGguf.F16));
		for (int p = 0; p < TOKENS.length; p++)
			assertThat(bf16[p]).as("position %d", p).containsExactly(f16[p]);
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "llama", "phi3", "qwen3" })
	@DisplayName("LoRA training on a BF16 model has the loss of the same model in F16")
	void trainingMatchesF16(String architecture, @TempDir Path dir) throws Exception {
		float bf16 = loss(SyntheticModel.write(dir, architecture, SyntheticGguf.BF16));
		assertThat(bf16).isFinite().isEqualTo(loss(SyntheticModel.write(dir, architecture, SyntheticGguf.F16)));
	}

	@Test
	@DisplayName("the dequantization event names the format")
	void eventNamesTheFormat() {
		assertThat(WeightDequantEvent.format(30)).isEqualTo("BF16");
	}

	private static float[][] logits(Path model) throws Exception {
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, CpuMatVec.INSTANCE);
		float[][] out = new float[TOKENS.length][];
		for (int p = 0; p < TOKENS.length; p++)
			out[p] = h.forward(ForwardRequest.withTokens("r", new int[] { TOKENS[p] }, p), SyntheticModel.WHOLE).logits();
		return out;
	}

	private static float loss(Path model) throws Exception {
		LoraAdapterSet adapters = SyntheticModel.adapters(model);
		return LoraTrainingHandlerFactory.create(model, SyntheticModel.WHOLE, adapters, CpuMatVec.INSTANCE)
				.computeGradients(TOKENS).lossSum();
	}

	private static GgufReader.QuantizedTensor tensor(int type, float[] values) {
		ByteBuffer b = ByteBuffer.allocate(values.length * (type == 0 ? 4 : 2)).order(ByteOrder.LITTLE_ENDIAN);
		for (float v : values) {
			if (type == 0)
				b.putFloat(v);
			else
				b.putShort((short) (Float.floatToRawIntBits(v) >>> 16));
		}
		return new GgufReader.QuantizedTensor("w", type, values.length, b.array());
	}
}
