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
import static org.assertj.core.api.InstanceOfAssertFactories.STRING;
import static org.junit.jupiter.api.Assumptions.abort;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A model that does not fit the free device memory, loaded through each handler with a device weight path (the
 * LLaMA family, Phi-3, Qwen3) on a card made small by allocations of the test's own:
 * <ul>
 * <li>{@code --gpu-layers auto} leaves free what the forward pass needs ({@link DeviceScratchBudget}), and a prefill
 * window wider than the host path's eight rows then runs without running out of device memory anywhere;
 * <li>on a card that is full all the same (an explicit layer count, another program), such a window finishes on the
 * CPU with the device's answer instead of failing the request.
 * </ul>
 */
@Tag("gpu")
@DisplayName("Weight upload on a card the model does not fit - every handler with a device weight path")
class HandlerUploadReserveDeviceTest {

	/** Wider than {@link PrefillWindowRegion#MAX_HOST_WINDOW}, so the batched device paths run. */
	private static final int WINDOW = 16;
	/** Kernel modules and norm weights that go up after the last layer, and other programs' use of the card. */
	private static final long SLACK = 16L << 20;

	private static GpuContext gpu;

	private final List<MemorySegment> ballast = new ArrayList<>();
	private final List<String> warnings = new ArrayList<>();
	private final List<String> budgets = new ArrayList<>();
	private final Handler sink = new Handler() {
		@Override
		public void publish(LogRecord r) {
			if (r.getLevel().intValue() >= Level.WARNING.intValue())
				warnings.add(r.getMessage());
			if (r.getMessage().contains("weight upload budget"))
				budgets.add(r.getMessage());
		}

		@Override
		public void flush() {
		}

		@Override
		public void close() {
		}
	};
	private final Logger logger = Logger.getLogger("cab.ml.juno.node");
	private String savedLayers;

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
	void listen() {
		savedLayers = System.getProperty(GpuLayerOffload.ENV_PROPERTY);
		System.setProperty(GpuLayerOffload.ENV_PROPERTY, GpuLayerOffload.AUTO);
		logger.addHandler(sink);
	}

	@AfterEach
	void restore() {
		logger.removeHandler(sink);
		freeBallast();
		if (savedLayers == null)
			System.clearProperty(GpuLayerOffload.ENV_PROPERTY);
		else
			System.setProperty(GpuLayerOffload.ENV_PROPERTY, savedLayers);
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "Phi-3.5-mini-instruct-Q4_K_M.gguf",
			"Qwen3-1.7B-Q4_K_M.gguf", "QuantFactory_Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct.Q4_1.gguf" })
	@DisplayName("auto stops the upload while the forward pass's memory is still free, and a wide window uses it")
	void autoLeavesTheForwardPassItsMemory(String file) throws Exception {
		Path model = model(file);
		LlamaConfig cfg = config(model);
		fillDevice(Files.size(model) * 55 / 100);
		long before = gpu.freeVramBytes();

		ShardContext shard = shard(cfg, cfg.numLayers(), true);
		CudaMatVec backend = new CudaMatVec(gpu);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, shard, backend);
		try {
			long after = gpu.freeVramBytes();
			long mirror = h.kvMirrorReserveDeviceBytes();
			long scratch = DeviceScratchBudget
					.reserveBytes(h.prefillWindowDeviceBytes(DeviceScratchBudget.RESERVED_WINDOW_ROWS), 0L);
			System.out.printf(Locale.ROOT, "UPLOAD-RESERVE %s free %d -> %d MiB, reserve %d + %d MiB%n", file,
					before >> 20, after >> 20, scratch >> 20, mirror >> 20);
			assertThat(before - after).as("weights on the device").isGreaterThan(before / 4);
			assertThat(mirror).as("KV mirror reserve of a handler that attends on the device").isPositive();
			assertThat(after).as("device memory left for the forward pass")
					.isGreaterThanOrEqualTo(scratch + mirror - SLACK);

			float[] logits = h.forwardBatch(BatchForwardRequest.withTokens("r", tokens(cfg), 0), shard).lastLogits();
			assertFinite(logits);
			assertThat(warnings).as("fallbacks from the device").noneMatch(w -> w.contains("out of device memory"));
		} finally {
			h.releaseGpuResources();
			backend.releaseScratch();
		}
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "Phi-3.5-mini-instruct-Q4_K_M.gguf",
			"Qwen3-1.7B-Q4_K_M.gguf" })
	@DisplayName("on a full card a wide window finishes on the CPU, close to the device's answer")
	void aFullCardFinishesTheWindowOnTheCpu(String file) throws Exception {
		Path model = model(file);
		LlamaConfig cfg = config(model);
		ShardContext shard = shard(cfg, 4, false);

		// The unconstrained answer; it also loads every kernel module while there is room for it.
		float[] expected = window(model, cfg, shard, false);
		float[] actual = window(model, cfg, shard, true);

		assertThat(warnings).as("the fallback is announced")
				.anyMatch(w -> w.contains("out of device memory in a") && w.contains("matmul"));
		int H = cfg.hiddenDim();
		for (int b = 0; b < WINDOW; b++) {
			double rel = relativeL2(actual, expected, b * H, (b + 1) * H);
			System.out.printf(Locale.ROOT, "FULL-CARD %s row %d relL2 %.5f%n", file, b, rel);
			assertThat(rel).as("row %d, CPU fallback against the device", b).isLessThan(0.05);
		}
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "Phi-3.5-mini-instruct-Q4_K_M.gguf",
			"Qwen3-1.7B-Q4_K_M.gguf" })
	@DisplayName("auto on a card without room for one layer beside the reserve uploads none and serves on the CPU")
	void noRoomForOneLayerServesOnTheCpu(String file) throws Exception {
		Path model = model(file);
		LlamaConfig cfg = config(model);
		fillDevice(80L << 20);
		ShardContext shard = shard(cfg, 4, false);
		CudaMatVec backend = new CudaMatVec(gpu);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, shard, backend);
		try {
			assertThat(budgets).singleElement(STRING).contains(" 0 MiB for 0 of 4 layers");
			assertFinite(h.forwardBatch(BatchForwardRequest.withTokens("r", tokens(cfg), 0), shard).activations());
		} finally {
			h.releaseGpuResources();
			backend.releaseScratch();
		}
	}

	/** One window through a fresh handler, on a card filled after the load when {@code full}. */
	private float[] window(Path model, LlamaConfig cfg, ShardContext shard, boolean full) throws Exception {
		CudaMatVec backend = new CudaMatVec(gpu);
		ForwardPassHandler h = ForwardPassHandlerLoader.load(model, shard, backend);
		try {
			if (full)
				fillDevice(0);
			return h.forwardBatch(BatchForwardRequest.withTokens("r", tokens(cfg), 0), shard).activations();
		} finally {
			freeBallast();
			h.releaseGpuResources();
			backend.releaseScratch();
		}
	}

	// ── helpers ────────────────────────────────────────────────────────────────

	/** Allocates device memory in shrinking chunks until about {@code leave} bytes are free. */
	private void fillDevice(long leave) {
		GpuBindings b = gpu.bindings();
		long smallest = leave == 0 ? 4L << 10 : 1L << 20;
		for (long chunk = 256L << 20; chunk >= smallest;) {
			if (gpu.freeVramBytes() - chunk < leave) {
				chunk >>= 1;
				continue;
			}
			try {
				ballast.add(b.deviceMalloc(gpu.deviceIndex(), chunk));
			} catch (IllegalStateException ex) {
				chunk >>= 1;
			}
		}
	}

	private void freeBallast() {
		for (MemorySegment s : ballast)
			gpu.bindings().deviceFree(s);
		ballast.clear();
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

	private static ShardContext shard(LlamaConfig cfg, int layers, boolean output) {
		return new ShardContext("upload-reserve", 0, layers, true, output, cfg.vocabSize(), cfg.hiddenDim(),
				cfg.numHeads());
	}

	private static int[] tokens(LlamaConfig cfg) {
		int[] t = new int[WINDOW];
		for (int i = 0; i < t.length; i++)
			t[i] = 1000 + (int) (7919L * i % (cfg.vocabSize() / 2));
		return t;
	}

	private static void assertFinite(float[] v) {
		for (float f : v)
			if (!Float.isFinite(f))
				throw new AssertionError("non-finite logit " + f);
	}

	private static double relativeL2(float[] actual, float[] expected, int from, int to) {
		double diff = 0, norm = 0;
		for (int i = from; i < to; i++) {
			double d = (double) actual[i] - expected[i];
			diff += d * d;
			norm += (double) expected[i] * expected[i];
		}
		return Math.sqrt(diff / norm);
	}
}
