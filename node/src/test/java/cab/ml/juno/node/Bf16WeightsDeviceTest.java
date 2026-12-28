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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Path;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** BF16 weights held as FP16 on the device: the same model as its F16 copy, and refused where FP16 cannot hold a weight. */
@Tag("gpu")
@DisplayName("BF16 weights on the device")
class Bf16WeightsDeviceTest {

	private static final int[] TOKENS = { 7, 301, 42, 5, 128, 9 };

	private static GpuContext gpu;

	@BeforeAll
	static void init() {
		assumeTrue(CudaAvailability.isAvailable(), "Skipping - no CUDA device");
		gpu = GpuContext.init(0);
	}

	@AfterAll
	static void destroy() {
		if (gpu != null)
			gpu.close();
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "llama", "phi3", "qwen3" })
	@DisplayName("the logits are those of the same model in F16, and the CPU's within 1% relative L2")
	void modelMatchesF16(String architecture, @TempDir Path dir) throws Exception {
		CudaMatVec cuda = new CudaMatVec(gpu);
		try {
			Path bf16 = SyntheticModel.write(dir, architecture, SyntheticGguf.BF16);
			float[][] actual = logits(bf16, cuda);
			float[][] f16 = logits(SyntheticModel.write(dir, architecture, SyntheticGguf.F16), cuda);
			float[][] cpu = logits(bf16, CpuMatVec.INSTANCE);
			for (int p = 0; p < TOKENS.length; p++) {
				assertThat(actual[p]).as("position %d", p).containsExactly(f16[p]);
				assertThat(relativeL2(actual[p], cpu[p])).as("position %d", p).isLessThan(0.01);
			}
		} finally {
			cuda.releaseScratch();
		}
	}

	@Test
	@DisplayName("a weight FP16 cannot hold is refused with the way out; the largest one it can hold is not")
	void refusesWeightsOutsideTheRange() {
		assertThatThrownBy(() -> DeviceHalfMatrix.uploadFromFloat32(gpu, new float[] { 1f, -70000f, 2f, 3f }, 2, 2))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("70000").hasMessageContaining("--cpu");
		DeviceHalfMatrix.uploadFromFloat32(gpu, new float[] { 1f, -65504f, 2f, 3f }, 2, 2).close();
	}

	static float[][] logits(Path model, MatVec backend) throws Exception {
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, backend);
		try {
			float[][] out = new float[TOKENS.length][];
			for (int p = 0; p < TOKENS.length; p++)
				out[p] = h.forward(ForwardRequest.withTokens("r", new int[] { TOKENS[p] }, p), SyntheticModel.WHOLE)
						.logits();
			return out;
		} finally {
			h.releaseGpuResources();
		}
	}

	private static double relativeL2(float[] actual, float[] expected) {
		double diff = 0, norm = 0;
		for (int i = 0; i < actual.length; i++) {
			double d = (double) actual[i] - expected[i];
			diff += d * d;
			norm += (double) expected[i] * expected[i];
		}
		return Math.sqrt(diff / norm);
	}
}
