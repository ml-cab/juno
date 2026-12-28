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

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.Random;

import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterConfig;
import cab.ml.juno.lora.LoraAdapterSet;

/**
 * Two-layer models of the LLaMA, Qwen2, Phi-3 and Qwen3 tensor layouts with every weight matrix in one GGUF tensor type, for tests
 * that compare formats or devices. Rows are 256 weights wide, so every packed format applies. Weights are multiples of 1/128
 * below 1, which F32, F16 and BF16 all hold exactly: models of one seed in those formats are the same model.
 */
final class SyntheticModel {

	static final int H = 256, HEADS = 4, KV_HEADS = 2, HEAD_DIM = H / HEADS, KV = KV_HEADS * HEAD_DIM, I = 512, VOCAB = 320,
			LAYERS = 2;

	static final ShardContext WHOLE = new ShardContext("synthetic", 0, LAYERS, true, true, VOCAB, H, HEADS);

	private SyntheticModel() {
	}

	/** Writes {@code <architecture>-<type>.gguf} under {@code dir}: {@code llama}, {@code qwen2} (Q/K/V biases), {@code phi3} or
	 * {@code qwen3}. */
	static Path write(Path dir, String architecture, int type) throws IOException {
		Random rnd = new Random(41);
		SyntheticGguf g = new SyntheticGguf().meta("general.architecture", architecture)
				.meta("general.name", architecture + "-" + type).meta(architecture + ".embedding_length", H)
				.meta(architecture + ".block_count", LAYERS).meta(architecture + ".attention.head_count", HEADS)
				.meta(architecture + ".attention.head_count_kv", KV_HEADS)
				.meta(architecture + ".attention.key_length", HEAD_DIM).meta(architecture + ".vocab_size", VOCAB)
				.meta(architecture + ".feed_forward_length", I)
				.meta(architecture + ".attention.layer_norm_rms_epsilon", 1e-5f)
				.meta(architecture + ".rope.freq_base", 10000f);
		matrix(g, rnd, type, "token_embd.weight", VOCAB, H);
		norm(g, "output_norm.weight", H);
		matrix(g, rnd, type, "output.weight", VOCAB, H);
		for (int li = 0; li < LAYERS; li++) {
			String p = "blk." + li + ".";
			norm(g, p + "attn_norm.weight", H);
			norm(g, p + "ffn_norm.weight", H);
			if (architecture.equals("phi3")) {
				matrix(g, rnd, type, p + "attn_qkv.weight", H + 2 * KV, H);
				matrix(g, rnd, type, p + "ffn_up.weight", 2 * I, H);
			} else {
				matrix(g, rnd, type, p + "attn_q.weight", H, H);
				matrix(g, rnd, type, p + "attn_k.weight", KV, H);
				matrix(g, rnd, type, p + "attn_v.weight", KV, H);
				matrix(g, rnd, type, p + "ffn_gate.weight", I, H);
				matrix(g, rnd, type, p + "ffn_up.weight", I, H);
			}
			if (architecture.equals("qwen2"))
				for (String projection : new String[] { "q", "k", "v" })
					bias(g, rnd, p + "attn_" + projection + ".bias", projection.equals("q") ? H : KV);
			if (architecture.equals("qwen3")) {
				norm(g, p + "attn_q_norm.weight", HEAD_DIM);
				norm(g, p + "attn_k_norm.weight", HEAD_DIM);
			}
			matrix(g, rnd, type, p + "attn_output.weight", H, H);
			matrix(g, rnd, type, p + "ffn_down.weight", H, I);
		}
		Files.createDirectories(dir);
		return g.write(dir.resolve(architecture + "-" + type + ".gguf"));
	}

	/** Rank 2 adapters on every projection for {@code model}, with a delta large enough to move its logits. */
	static LoraAdapterSet adapters(Path model) throws IOException {
		LoraAdapterSet set;
		try (GgufReader r = GgufReader.open(model)) {
			String architecture = r.metaString("general.architecture");
			LoraModelLayout layout = architecture.equals("qwen3") ? LoraModelLayout.qwen3(Qwen3Config.from(r))
					: LoraModelLayout.forArchitecture(architecture, LlamaConfig.from(r));
			set = LoraInitializer.create(layout, EnumSet.allOf(LoraProjection.class), LoraAdapterConfig.legacy(2, 2f), new Random(5));
		}
		Random rnd = new Random(6);
		for (LoraAdapter a : set.all())
			for (int i = 0; i < a.b().length; i++)
				a.b()[i] = (float) rnd.nextGaussian() * 0.5f;
		return set;
	}

	private static void matrix(SyntheticGguf g, Random rnd, int type, String name, int rows, int cols) {
		float[] w = new float[rows * cols];
		for (int i = 0; i < w.length; i++)
			w[i] = Math.clamp(Math.round(rnd.nextGaussian() * 8), -127, 127) / 128f;
		g.raw(name, type, LoraMerge.requantize(w, type, cols, rows), cols, rows);
	}

	private static void bias(SyntheticGguf g, Random rnd, String name, int n) {
		float[] b = new float[n];
		for (int i = 0; i < n; i++)
			b[i] = (float) rnd.nextGaussian();
		g.tensor(name, SyntheticGguf.F32, b, n);
	}

	private static void norm(SyntheticGguf g, String name, int n) {
		float[] ones = new float[n];
		Arrays.fill(ones, 1f);
		g.tensor(name, SyntheticGguf.F32, ones, n);
	}
}
