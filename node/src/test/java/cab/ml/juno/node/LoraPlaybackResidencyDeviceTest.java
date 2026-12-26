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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import cab.ml.juno.lora.LoraAdapterSet;

/**
 * Adapter playback holds the frozen weights on the device as plain inference does: packed where a kernel multiplies the
 * format, FP16 elsewhere, never FP32 unless {@code --lora-microbatch} above 1 asks for it. Training keeps FP32.
 */
@Tag("gpu")
@DisplayName("LoRA playback residency")
class LoraPlaybackResidencyDeviceTest {

	private static final int[] TOKENS = { 7, 301, 42, 5, 128, 9, 77, 250, 31, 4, 199, 63, 12, 300, 8, 90, 171, 2, 55, 260 };
	private static final String[] PROPERTIES = { LoraMmqPolicy.PLAY_PATH_PROPERTY, LoraMicrobatch.PROPERTY,
			MmqOptions.ENV_PROPERTY };

	private static GpuContext gpu;

	private final String[] saved = new String[PROPERTIES.length];
	private CudaMatVec cuda;

	@TempDir
	Path dir;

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

	@BeforeEach
	void playbackContext() {
		for (int i = 0; i < PROPERTIES.length; i++) {
			saved[i] = System.getProperty(PROPERTIES[i]);
			System.clearProperty(PROPERTIES[i]);
		}
		System.setProperty(LoraMmqPolicy.PLAY_PATH_PROPERTY, "adapter.lora");
		cuda = new CudaMatVec(gpu);
	}

	@AfterEach
	void restore() {
		cuda.releaseScratch();
		for (int i = 0; i < PROPERTIES.length; i++) {
			if (saved[i] == null)
				System.clearProperty(PROPERTIES[i]);
			else
				System.setProperty(PROPERTIES[i], saved[i]);
		}
	}

	@ParameterizedTest(name = "{0}, GGUF type {1}, --mmq {2}")
	@CsvSource({ "llama,12,auto,15,packed", "phi3,12,auto,8,packed", "qwen3,12,auto,14,packed", "llama,30,auto,15,FP16",
			"phi3,30,auto,8,FP16", "qwen3,30,auto,14,FP16", "llama,12,off,15,FP16", "phi3,12,off,8,FP16",
			"qwen3,12,off,14,FP16" })
	@DisplayName("every matrix is held packed or in FP16, and the adapter's logits are the CPU's within 3% relative L2")
	void holdsWeightsAsInference(String architecture, int type, String mmq, int matrices, String form) throws Exception {
		System.setProperty(MmqOptions.ENV_PROPERTY, mmq);
		Path model = SyntheticModel.write(dir, architecture, type);
		LoraAdapterSet adapters = SyntheticModel.adapters(model);
		float[][] expected = logits(ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, CpuMatVec.INSTANCE, adapters));

		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, cuda, adapters);
		try {
			assertThat(heldForms(h)).hasSize(matrices).containsOnly(form);
			float[][] actual = logits(h);
			double worst = 0;
			for (int p = 0; p < TOKENS.length; p++)
				worst = Math.max(worst, relativeL2(actual[p], expected[p]));
			System.out.printf(Locale.ROOT, "LORA-PLAYBACK %s type %d mmq %s worst relL2 %.5f%n", architecture, type, mmq, worst);
			assertThat(worst).isLessThan(0.03);
		} finally {
			h.releaseGpuResources();
		}
	}

	@Test
	@DisplayName("a prompt read as one window leaves the logits of the same prompt read token by token")
	void windowMatchesTokenByToken() throws Exception {
		Path model = SyntheticModel.write(dir, "llama", SyntheticGguf.BF16);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, cuda, SyntheticModel.adapters(model));
		try {
			float[] single = logits(h)[TOKENS.length - 1];
			float[] window = h.forwardBatch(BatchForwardRequest.withTokens("window", TOKENS, 0), SyntheticModel.WHOLE)
					.lastLogits();
			assertThat(relativeL2(window, single)).isLessThan(0.01);
		} finally {
			h.releaseGpuResources();
		}
	}

	@Test
	@DisplayName("an explicit --lora-microbatch above 1, and training, keep FP32")
	void fp32WhereAskedFor() throws Exception {
		Path model = SyntheticModel.write(dir, "llama", 12);
		System.setProperty(LoraMicrobatch.PROPERTY, "8");
		assertThat(heldForms(model)).containsOnly("FP32");
		System.clearProperty(LoraMicrobatch.PROPERTY);
		System.clearProperty(LoraMmqPolicy.PLAY_PATH_PROPERTY);
		assertThat(heldForms(model)).containsOnly("FP32");
	}

	private List<String> heldForms(Path model) throws Exception {
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, SyntheticModel.WHOLE, cuda, SyntheticModel.adapters(model));
		try {
			return heldForms(h);
		} finally {
			h.releaseGpuResources();
		}
	}

	/** The form of every device matrix the handler's fields hold. */
	private static List<String> heldForms(ForwardPassHandler h) throws ReflectiveOperationException {
		List<String> forms = new ArrayList<>();
		for (Field f : h.getClass().getDeclaredFields()) {
			f.setAccessible(true);
			Object value = java.lang.reflect.Modifier.isStatic(f.getModifiers()) ? null : f.get(h);
			for (Object o : value instanceof Object[] a ? a : new Object[] { value })
				addForm(o, forms);
		}
		return forms;
	}

	private static void addForm(Object o, List<String> forms) {
		if (o instanceof LoraResidentWeights.UploadSlot s) {
			addForm(s.q4(), forms);
			addForm(s.fp(), forms);
		} else if (o instanceof ResidentQ4KWeight) {
			forms.add("packed");
		} else if (o instanceof ResidentWeightMatrix m) {
			forms.add(m.supportsBatchedSgemm() ? "FP32" : "FP16");
		}
	}

	private static float[][] logits(ForwardPassHandler h) {
		float[][] out = new float[TOKENS.length][];
		for (int p = 0; p < TOKENS.length; p++)
			out[p] = h.forward(ForwardRequest.withTokens("r", new int[] { TOKENS[p] }, p), SyntheticModel.WHOLE).logits();
		return out;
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
