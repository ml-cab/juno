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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Device bytes of an upload, known from the file's header before anything is uploaded. */
@DisplayName("WeightUploadPlan")
class WeightUploadPlanTest {

	private static final int Q4_K = 12, Q6_K = 14, Q4_1 = 3, IQ4_XS = 23;
	private static final long MIB = 1L << 20;
	private static final int H = 2048, KV = 512, I = 4096;

	@TempDir
	Path dir;

	/** One layer of the LLaMA shape in {@code type}, and an output projection of 1024 rows in {@code outputType}. */
	private GgufReader llama(int type, int outputType, String outputName) throws IOException {
		SyntheticGguf g = new SyntheticGguf().meta("general.architecture", "llama");
		zeros(g, "blk.0.attn_q.weight", type, H, H);
		zeros(g, "blk.0.attn_k.weight", type, KV, H);
		zeros(g, "blk.0.attn_v.weight", type, KV, H);
		zeros(g, "blk.0.attn_output.weight", type, H, H);
		zeros(g, "blk.0.ffn_gate.weight", type, I, H);
		zeros(g, "blk.0.ffn_up.weight", type, I, H);
		zeros(g, "blk.0.ffn_down.weight", type, H, I);
		zeros(g, outputName, outputType, 1024, H);
		return GgufReader.open(g.write(dir.resolve("llama-" + type + "-" + outputName + ".gguf")));
	}

	static void zeros(SyntheticGguf g, String name, int type, int rows, int cols) {
		g.raw(name, type, new byte[(int) GgufReader.rawByteCount(type, (long) rows * cols)], cols, rows);
	}

	/** Weights of the layer above: Q and O 2048 x 2048, K and V 512 x 2048, the FFN three times 4096 x 2048. */
	private static final long LAYER_WEIGHTS = 2L * H * H + 2L * KV * H + 3L * I * H;

	@Test
	@DisplayName("a Q4_1 and an IQ4_XS matrix are counted at 2 bytes a weight, not at their size in the file")
	void formatsWithoutAPackedKernelAreCountedExpanded() throws IOException {
		for (int type : new int[] { Q4_1, IQ4_XS })
			try (GgufReader r = llama(type, type, "output.weight")) {
				WeightUploadPlan plan = WeightUploadPlan.of(r, 0, 1, true, true, Short.BYTES);
				assertThat(plan.layerBytes(0)).as("type %d", type).isEqualTo(2 * LAYER_WEIGHTS);
				assertThat(plan.outputBytes()).isEqualTo(2L * 1024 * H);
				assertThat(plan.matrices()).hasSize(8).allMatch(m -> !m.packed())
						.allMatch(m -> m.fileBytes() < m.deviceBytes());
			}
	}

	@Test
	@DisplayName("a packed matrix is counted in the device layout, in whole driver pages")
	void packedMatricesAreCountedInTheDeviceLayout() throws IOException {
		try (GgufReader r = llama(Q4_K, Q6_K, "output.weight")) {
			WeightUploadPlan plan = WeightUploadPlan.of(r, 0, 1, true, true, Short.BYTES);
			// Q4_K, 0.5625 bytes a weight: 2048 x 2048 is 2.25 MiB, two pages; 512 x 2048 is 576 KiB, which shares one.
			assertThat(plan.layerBytes(0))
					.isEqualTo(2 * 4 * MIB + 2 * 576 * 1024 + 3 * 6 * MIB);
			// Q6_K, 224 device bytes per 256 weights: 1.75 MiB.
			assertThat(plan.outputBytes()).isEqualTo(2 * MIB);
			assertThat(plan.matrices()).allMatch(WeightUploadPlan.Matrix::packed);
		}
	}

	@Test
	@DisplayName("without packed kernels every format is expanded, to FP32 on a backend without FP16 kernels")
	void withoutPackedKernelsEverythingIsExpanded() throws IOException {
		try (GgufReader r = llama(Q4_K, Q6_K, "output.weight")) {
			assertThat(WeightUploadPlan.of(r, 0, 1, true, false, Short.BYTES).layerBytes(0)).isEqualTo(2 * LAYER_WEIGHTS);
			assertThat(WeightUploadPlan.of(r, 0, 1, true, false, Float.BYTES).layerBytes(0)).isEqualTo(4 * LAYER_WEIGHTS);
		}
	}

	@Test
	@DisplayName("a row that does not fill whole 256-weight blocks is expanded whatever its format")
	void aRowThatIsNotAMultipleOf256IsExpanded() throws IOException {
		SyntheticGguf g = new SyntheticGguf().meta("general.architecture", "llama");
		zeros(g, "blk.0.attn_q.weight", 8 /* Q8_0 */, 1024, 1056);
		try (GgufReader r = GgufReader.open(g.write(dir.resolve("rows.gguf")))) {
			WeightUploadPlan plan = WeightUploadPlan.of(r, 0, 1, false, true, Short.BYTES);
			assertThat(plan.matrices()).singleElement().matches(m -> !m.packed());
			assertThat(plan.layerBytes(0)).isEqualTo(4 * MIB);
		}
	}

	@Test
	@DisplayName("tied embeddings: the output projection is the token table; a shard without one counts none")
	void theOutputProjectionMayBeTheTokenTable() throws IOException {
		try (GgufReader r = llama(Q4_K, Q4_1, "token_embd.weight")) {
			assertThat(WeightUploadPlan.of(r, 0, 1, true, true, Short.BYTES).outputBytes()).isEqualTo(2L * 1024 * H);
			assertThat(WeightUploadPlan.of(r, 0, 1, false, true, Short.BYTES).outputBytes()).isZero();
		}
	}

	@Test
	@DisplayName("Phi-3's fused matrices stay one matrix packed, and are one per part expanded")
	void fusedMatricesAreSplitOnlyWhenExpanded() throws IOException {
		for (int type : new int[] { Q4_K, Q4_1 }) {
			SyntheticGguf g = new SyntheticGguf().meta("general.architecture", "phi3");
			zeros(g, "blk.0.attn_qkv.weight", type, H + 2 * KV, H);
			zeros(g, "blk.0.attn_output.weight", type, H, H);
			zeros(g, "blk.0.ffn_up.weight", type, 2 * I, H);
			zeros(g, "blk.0.ffn_down.weight", type, H, I);
			try (GgufReader r = GgufReader.open(g.write(dir.resolve("phi3-" + type + ".gguf")))) {
				WeightUploadPlan plan = WeightUploadPlan.of(r, 0, 1, false, true, Short.BYTES);
				if (type == Q4_K) {
					assertThat(plan.matrices()).hasSize(4);
					// 3072 x 2048 is 3.375 MiB, 2048 x 2048 2.25, 8192 x 2048 9, 2048 x 4096 4.5
					assertThat(plan.layerBytes(0)).isEqualTo((4 + 4 + 10 + 6) * MIB);
				} else {
					assertThat(plan.matrices()).extracting(WeightUploadPlan.Matrix::rows)
							.containsExactlyInAnyOrder(H, KV, KV, H, I, I, H);
					assertThat(plan.layerBytes(0)).isEqualTo(2 * LAYER_WEIGHTS);
				}
			}
		}
	}

	@Test
	@DisplayName("layers are the shard's own: a later shard counts from its first layer")
	void layersAreCountedFromTheShardsStart() throws IOException {
		SyntheticGguf g = new SyntheticGguf().meta("general.architecture", "llama");
		zeros(g, "blk.0.attn_q.weight", Q4_K, H, H);
		zeros(g, "blk.1.attn_q.weight", Q4_1, H, H);
		try (GgufReader r = GgufReader.open(g.write(dir.resolve("two.gguf")))) {
			assertThat(WeightUploadPlan.of(r, 1, 2, false, true, Short.BYTES).layerBytes(0)).isEqualTo(8 * MIB);
			assertThat(WeightUploadPlan.of(r, 0, 2, false, true, Short.BYTES).layerBytes(0)).isEqualTo(4 * MIB);
		}
	}

	@Test
	@DisplayName("an allocation over 1 MiB takes whole pages, a smaller one its own size")
	void pages() {
		assertThat(WeightUploadPlan.pageBytes(MIB)).isEqualTo(MIB);
		assertThat(WeightUploadPlan.pageBytes(MIB + 1)).isEqualTo(2 * MIB);
		assertThat(WeightUploadPlan.pageBytes(2 * MIB)).isEqualTo(2 * MIB);
		assertThat(WeightUploadPlan.pageBytes(2 * MIB + 1)).isEqualTo(4 * MIB);
	}
}
