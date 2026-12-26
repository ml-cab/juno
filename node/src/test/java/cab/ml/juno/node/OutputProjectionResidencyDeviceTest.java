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
import static org.junit.jupiter.api.Assumptions.abort;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.lang.reflect.Field;
import java.nio.file.Files;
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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The Phi-3 and Qwen3 output projection on the device: packed in the file's format when a kernel multiplies it, FP16 under
 * {@code --mmq off}. Either way its logits are those of the float matrix on the host, which the CPU backend serves, over
 * the same hidden states.
 */
@Tag("gpu")
@DisplayName("Output projection on the device - Phi-3 and Qwen3")
class OutputProjectionResidencyDeviceTest {

	private static final int LAYERS = 4;
	private static final int POSITIONS = 24;

	private static GpuContext gpu;

	private String savedLayers, savedMmq;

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
	void save() {
		savedLayers = System.getProperty(GpuLayerOffload.ENV_PROPERTY);
		savedMmq = System.getProperty(MmqOptions.ENV_PROPERTY);
		// The output projection of a shard that ends early goes up only when every layer is asked for.
		System.setProperty(GpuLayerOffload.ENV_PROPERTY, GpuLayerOffload.ALL);
	}

	@AfterEach
	void restore() {
		set(GpuLayerOffload.ENV_PROPERTY, savedLayers);
		set(MmqOptions.ENV_PROPERTY, savedMmq);
	}

	private static void set(String key, String value) {
		if (value == null)
			System.clearProperty(key);
		else
			System.setProperty(key, value);
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "Phi-3.5-mini-instruct-Q4_K_M.gguf", "Qwen3-1.7B-Q4_K_M.gguf" })
	@DisplayName("stays packed, and its logits are the float matrix's within 2% relative L2 with the same first choice")
	void packedLogitsMatchTheHostMatrix(String file) throws Exception {
		System.setProperty(MmqOptions.ENV_PROPERTY, MmqOptions.AUTO);
		check(model(file), "outputProjQ4Dev", 0.02);
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "Phi-3.5-mini-instruct-Q4_K_M.gguf", "Qwen3-1.7B-Q4_K_M.gguf" })
	@DisplayName("--mmq off keeps the FP16 matrix, with the same bar")
	void fp16LogitsMatchTheHostMatrix(String file) throws Exception {
		System.setProperty(MmqOptions.ENV_PROPERTY, MmqOptions.OFF);
		check(model(file), "outputProjDev", 0.02);
	}

	private void check(Path model, String heldIn, double bar) throws Exception {
		LlamaConfig cfg = config(model);
		CudaMatVec backend = new CudaMatVec(gpu);
		float[][] hidden = new float[POSITIONS][];
		float[][] logits = new float[POSITIONS][];
		ShardContext headless = shard(cfg, false), whole = shard(cfg, true);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, headless, backend);
		try {
			for (int p = 0; p < POSITIONS; p++)
				hidden[p] = h.forward(ForwardRequest.withTokens("r", new int[] { token(cfg, 0, p) }, p), headless)
						.activations();
		} finally {
			h.releaseGpuResources();
		}
		h = ForwardPassHandlerLoader.load(model, whole, backend);
		try {
			for (String field : new String[] { "outputProjQ4Dev", "outputProjDev" })
				assertThat(read(h, field) != null).as(field).isEqualTo(field.equals(heldIn));
			for (int p = 0; p < POSITIONS; p++)
				logits[p] = h.forward(ForwardRequest.withTokens("r", new int[] { token(cfg, 0, p) }, p), whole).logits();

			float[] matrix = (float[]) read(h, "outputProj"), norm = (float[]) read(h, "outputNorm");
			int cols = cfg.hiddenDim(), rows = matrix.length / cols;
			double worst = 0;
			for (int p = 0; p < POSITIONS; p++) {
				float[] expected = LlamaTransformerHandler.matVec(matrix,
						LlamaTransformerHandler.rmsNorm(hidden[p], norm, cfg.rmsNormEps()), rows, cols);
				assertThat(logits[p]).hasSize(rows);
				worst = Math.max(worst, relativeL2(logits[p], expected));
				assertThat(argmax(logits[p])).as("first choice at position %d", p).isEqualTo(argmax(expected));
			}
			System.out.printf(Locale.ROOT, "OUTPUT-PROJECTION %s %s worst relL2 %.5f%n", model.getFileName(), heldIn, worst);
			assertThat(worst).isLessThan(bar);
			// Packed rows only: an FP16 batch goes through the matmul library, which rounds with the batch width.
			if (heldIn.equals("outputProjQ4Dev"))
				for (int n : new int[] { 3, 12 })
					decodeBatchMatchesSingle(h, whole, cfg, n);
		} finally {
			h.releaseGpuResources();
			backend.releaseScratch();
		}
	}

	/** A request's logits do not depend on how many requests share its decode step. */
	private static void decodeBatchMatchesSingle(ForwardPassHandler h, ShardContext shard, LlamaConfig cfg, int n) {
		List<String> ids = new ArrayList<>();
		int[] tokens = new int[n];
		for (int r = 0; r < n; r++) {
			ids.add("batch" + n + "-" + r);
			tokens[r] = token(cfg, r, 0);
		}
		float[][] batch = h.forwardMultiDecode(MultiDecodeForwardRequest.withTokens(ids, tokens, new int[n]), shard)
				.logits();
		for (int r = 0; r < n; r++) {
			float[] alone = h.forward(ForwardRequest.withTokens("alone" + n + "-" + r, new int[] { tokens[r] }, 0), shard)
					.logits();
			assertThat(java.util.Arrays.mismatch(batch[r], alone)).as("row %d of %d", r, n).isEqualTo(-1);
		}
	}

	private static Object read(Object handler, String field) throws ReflectiveOperationException {
		Field f = handler.getClass().getDeclaredField(field);
		f.setAccessible(true);
		return f.get(handler);
	}

	/** {@code models/<file>} in the nearest folder at or above the working directory that has it. */
	private static Path model(String file) {
		for (Path dir = Path.of(System.getProperty("user.dir")); dir != null; dir = dir.getParent()) {
			Path model = dir.resolve("models").resolve(file);
			if (Files.exists(model))
				return model;
		}
		return abort("Skipping - no models/" + file + " here or in a folder above");
	}

	private static LlamaConfig config(Path model) throws Exception {
		try (GgufReader r = GgufReader.open(model)) {
			return LlamaConfig.from(r);
		}
	}

	private static ShardContext shard(LlamaConfig cfg, boolean output) {
		return new ShardContext("output-projection", 0, LAYERS, true, output, cfg.vocabSize(), cfg.hiddenDim(),
				cfg.numHeads());
	}

	private static int token(LlamaConfig cfg, int request, int position) {
		return 1000 + (int) (7919L * (31L * request + position) % (cfg.vocabSize() / 2));
	}

	private static int argmax(float[] v) {
		int best = 0;
		for (int i = 1; i < v.length; i++)
			if (v[i] > v[best])
				best = i;
		return best;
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
