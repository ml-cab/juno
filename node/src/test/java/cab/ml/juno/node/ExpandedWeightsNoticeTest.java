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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.ExpandedWeightsNotice.Packing;

@DisplayName("ExpandedWeightsNotice")
class ExpandedWeightsNoticeTest {

	private static final int F16 = 1, Q4_1 = 3, Q8_0 = 8, Q4_K = 12, Q6_K = 14, IQ4_XS = 23;

	@TempDir
	Path dir;

	private String savedMmq, savedLayers;

	@BeforeEach
	void save() {
		savedMmq = System.getProperty(MmqOptions.ENV_PROPERTY);
		savedLayers = System.getProperty(GpuLayerOffload.ENV_PROPERTY);
		System.setProperty(MmqOptions.ENV_PROPERTY, "on");
		ExpandedWeightsNotice.resetForTest();
	}

	@AfterEach
	void restore() {
		set(MmqOptions.ENV_PROPERTY, savedMmq);
		set(GpuLayerOffload.ENV_PROPERTY, savedLayers);
		ExpandedWeightsNotice.resetForTest();
	}

	private static void set(String key, String value) {
		if (value == null)
			System.clearProperty(key);
		else
			System.setProperty(key, value);
	}

	/** Three layers whose two matrices are in {@code q} and {@code down}, with an output projection in {@code output}. */
	private GgufReader model(String arch, int q, int down, int output, int cols) throws IOException {
		SyntheticGguf g = new SyntheticGguf().meta("general.architecture", arch).meta(arch + ".block_count", 3);
		for (int i = 0; i < 3; i++) {
			WeightUploadPlanTest.zeros(g, "blk." + i + ".attn_q.weight", q, 64, cols);
			WeightUploadPlanTest.zeros(g, "blk." + i + ".ffn_down.weight", down, 64, cols);
		}
		WeightUploadPlanTest.zeros(g, "output.weight", output, 64, cols);
		return GgufReader.open(g.write(dir.resolve(arch + q + "-" + down + "-" + output + "-" + cols + ".gguf")));
	}

	private static String text(GgufReader r, String backend, Packing packing, int bytes) {
		return ExpandedWeightsNotice.text(
				WeightUploadPlan.of(r, 0, 3, true, packing == Packing.KERNELS, bytes), backend, packing, bytes);
	}

	@Test
	@DisplayName("names the format, its bytes per weight in the file, the backend and the bytes per weight on the device")
	void namesFormatBackendAndBytes() throws IOException {
		try (GgufReader r = model("llama", Q4_1, Q4_1, Q4_1, 256)) {
			assertThat(text(r, "cuda", Packing.KERNELS, 2)).contains("Q4_1").contains("0.63").contains("CUDA")
					.contains("FP16").contains("2.0 bytes per weight").contains("no packed kernel");
		}
	}

	@Test
	@DisplayName("lists each expanded format once and leaves the packed ones out")
	void listsExpandedFormatsOnly() throws IOException {
		try (GgufReader r = model("llama", IQ4_XS, Q4_1, Q6_K, 256)) {
			String text = text(r, "cuda", Packing.KERNELS, 2);
			assertThat(text).containsOnlyOnce("Q4_1").containsOnlyOnce("IQ4_XS").doesNotContain("Q6_K");
		}
	}

	@Test
	@DisplayName("is silent for a packed file, and for F16 weights, which take no more than in the file")
	void silentWhenNothingGrows() throws IOException {
		try (GgufReader r = model("llama", Q4_K, Q8_0, Q6_K, 256)) {
			assertThat(text(r, "cuda", Packing.KERNELS, 2)).isNull();
		}
		try (GgufReader r = model("llama", F16, F16, F16, 256)) {
			assertThat(text(r, "cuda", Packing.KERNELS, 2)).isNull();
			assertThat(text(r, "rocm", Packing.NO_BACKEND_KERNELS, 4)).as("FP32 resident").contains("F16")
					.contains("FP32").contains("4.0 bytes per weight");
		}
	}

	@Test
	@DisplayName("gives the reason: the row width, --mmq off, the backend, a kernel that did not load, --lora-microbatch")
	void givesTheReason() throws IOException {
		try (GgufReader r = model("llama", Q8_0, Q8_0, Q8_0, 288)) {
			assertThat(text(r, "cuda", Packing.KERNELS, 2)).contains("Q8_0").contains("288").contains("256");
		}
		try (GgufReader r = model("llama", Q4_K, Q4_K, Q6_K, 256)) {
			assertThat(text(r, "cuda", Packing.OFF, 2)).contains("Q4_K").contains("Q6_K").contains("--mmq off");
			assertThat(text(r, "rocm", Packing.NO_BACKEND_KERNELS, 2)).contains("ROCm");
			assertThat(text(r, "cuda", Packing.NOT_LOADED, 2)).contains("did not load");
			assertThat(text(r, "cuda", Packing.LORA_MICROBATCH, 4)).contains("--lora-microbatch").contains("4.0 bytes per weight");
		}
	}

	@Test
	@DisplayName("is logged once per model, whatever the number of tensors or shards")
	void loggedOncePerModel() throws IOException {
		List<LogRecord> seen = new ArrayList<>();
		Handler sink = new Handler() {
			@Override
			public void publish(LogRecord r) {
				seen.add(r);
			}

			@Override
			public void flush() {
			}

			@Override
			public void close() {
			}
		};
		Logger log = Logger.getLogger(ExpandedWeightsNotice.class.getName());
		log.addHandler(sink);
		try (GgufReader r = model("llama", Q4_1, Q4_1, Q4_1, 256); GgufReader packed = model("llama", Q4_K, Q4_K, Q6_K, 256)) {
			for (int shard = 0; shard < 3; shard++)
				ExpandedWeightsNotice.announce("Llama", r, "cuda", Packing.KERNELS, 2, true);
			assertThat(seen).singleElement().matches(l -> l.getLevel() == Level.WARNING)
					.matches(l -> l.getMessage().startsWith("Llama: ") && l.getMessage().contains("Q4_1"));
			ExpandedWeightsNotice.announce("Llama", packed, "cuda", Packing.KERNELS, 2, true);
			assertThat(seen).as("a packed file").hasSize(1);
			ExpandedWeightsNotice.announce("Llama", packed, "cuda", Packing.OFF, 2, true);
			assertThat(seen).as("the user's own choice is told, not warned about").hasSize(2);
			assertThat(seen.get(1).getLevel()).isEqualTo(Level.INFO);
		} finally {
			log.removeHandler(sink);
		}
	}

	@Test
	@DisplayName("the console says it before the load, on a GPU launch of a handler that uploads weights")
	void consoleNotice() throws IOException {
		System.clearProperty(GpuLayerOffload.ENV_PROPERTY);
		try (GgufReader r = model("llama", Q4_1, Q4_1, Q4_1, 256); GgufReader packed = model("llama", Q4_K, Q4_K, Q6_K, 256);
				GgufReader phi2 = model("phi2", Q4_1, Q4_1, Q4_1, 256); GgufReader bert = model("bert", Q8_0, Q8_0, Q8_0, 288)) {
			assertThat(ExpandedWeightsNotice.consoleNotice(r, false, false, true)).contains("Q4_1").contains("CUDA");
			assertThat(ExpandedWeightsNotice.consoleNotice(packed, false, false, true)).as("packed").isNull();
			assertThat(ExpandedWeightsNotice.consoleNotice(r, false, true, true)).as("CPU").isNull();
			assertThat(ExpandedWeightsNotice.consoleNotice(r, true, false, true)).as("LoRA says its own").isNull();
			assertThat(ExpandedWeightsNotice.consoleNotice(phi2, false, false, true)).as("a CPU-only handler").isNull();
			assertThat(ExpandedWeightsNotice.consoleNotice(bert, false, false, true)).as("an encoder").isNull();
			System.setProperty(MmqOptions.ENV_PROPERTY, "off");
			assertThat(ExpandedWeightsNotice.consoleNotice(packed, false, false, true)).as("--mmq off, asked for").isNull();
			System.setProperty(GpuLayerOffload.ENV_PROPERTY, "0");
			assertThat(ExpandedWeightsNotice.consoleNotice(r, false, false, true)).as("--gpu-layers 0").isNull();
		}
	}
}
