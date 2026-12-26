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

import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import cab.ml.juno.lora.LoraAdapterSet;

/** How a prompt is cut into windows must not change what an adapter answers: every projection's delta and bias counts. */
@DisplayName("LoRA playback reads a prompt window as it reads single tokens")
class LoraPlaybackWindowTest {

	private static final int[] PROMPT = { 7, 301, 42, 5, 128, 9, 77, 250, 31, 4, 199, 63 };

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "llama", "qwen2", "phi3", "qwen3" })
	@DisplayName("adapters on every projection: the last logits of one window equal those of twelve single tokens")
	void windowEqualsSingleTokens(String architecture, @TempDir Path dir) throws Exception {
		Path model = SyntheticModel.write(dir, architecture, SyntheticGguf.F32);
		LoraAdapterSet adapters = SyntheticModel.adapters(model);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, CpuMatVec.INSTANCE, adapters);

		float[] single = null;
		for (int p = 0; p < PROMPT.length; p++)
			single = h.forward(ForwardRequest.withTokens("single", new int[] { PROMPT[p] }, p), SyntheticModel.WHOLE)
					.logits();
		float[] window = h.forwardBatch(BatchForwardRequest.withTokens("window", PROMPT, 0), SyntheticModel.WHOLE)
				.lastLogits();

		for (int i = 0; i < single.length; i++)
			assertThat(window[i]).as("logit %d", i).isCloseTo(single[i], within(1e-3f * Math.max(1f, Math.abs(single[i]))));
	}
}
