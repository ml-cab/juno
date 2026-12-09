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

import static cab.ml.juno.node.BertEncoderHandlerTest.EPS;
import static cab.ml.juno.node.BertEncoderHandlerTest.FF;
import static cab.ml.juno.node.BertEncoderHandlerTest.H;
import static cab.ml.juno.node.BertEncoderHandlerTest.HEADS;
import static cab.ml.juno.node.BertEncoderHandlerTest.LAYERS;
import static cab.ml.juno.node.BertEncoderHandlerTest.VOCAB;
import static cab.ml.juno.node.BertEncoderHandlerTest.add;
import static cab.ml.juno.node.BertEncoderHandlerTest.around1;
import static cab.ml.juno.node.BertEncoderHandlerTest.attend;
import static cab.ml.juno.node.BertEncoderHandlerTest.f32;
import static cab.ml.juno.node.BertEncoderHandlerTest.gauss;
import static cab.ml.juno.node.BertEncoderHandlerTest.lin;
import static cab.ml.juno.node.BertEncoderHandlerTest.ln;
import static cab.ml.juno.node.BertEncoderHandlerTest.w;
import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link NomicBertEncoderHandler} on a 2-layer synthetic {@code nomic-bert} file against a double-precision
 * reference: fused Q/K/V split in that order, split-half RoPE on Q and K, SiLU on the gate times the up
 * projection, no biases.
 */
@DisplayName("NomicBertEncoderHandler")
class NomicBertEncoderHandlerTest {

	static final float THETA = 1000f;

	@TempDir
	Path dir;

	static Map<String, Object[]> tensors(long seed) {
		Map<String, Object[]> t = new LinkedHashMap<>();
		Random rnd = new Random(seed);
		t.put("token_embd.weight", new Object[] { new long[] { H, VOCAB }, gauss(rnd, H * VOCAB, 1.0) });
		t.put("token_types.weight", new Object[] { new long[] { H, 2 }, gauss(rnd, H * 2, 0.5) });
		t.put("token_embd_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
		t.put("token_embd_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
		for (int l = 0; l < LAYERS; l++) {
			String p = "blk." + l + ".";
			t.put(p + "attn_qkv.weight", new Object[] { new long[] { H, 3 * H }, gauss(rnd, 3 * H * H, 0.5) });
			t.put(p + "attn_output.weight", new Object[] { new long[] { H, H }, gauss(rnd, H * H, 0.4) });
			t.put(p + "attn_output_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
			t.put(p + "attn_output_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
			t.put(p + "ffn_gate.weight", new Object[] { new long[] { H, FF }, gauss(rnd, H * FF, 0.4) });
			t.put(p + "ffn_up.weight", new Object[] { new long[] { H, FF }, gauss(rnd, H * FF, 0.4) });
			t.put(p + "ffn_down.weight", new Object[] { new long[] { FF, H }, gauss(rnd, FF * H, 0.3) });
			t.put(p + "layer_output_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
			t.put(p + "layer_output_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
		}
		return t;
	}

	static Path write(Path dir, Map<String, Object[]> tensors) throws IOException {
		Phi3TransformerHandlerTest.GgufAssembler g = new Phi3TransformerHandlerTest.GgufAssembler();
		g.addString("general.architecture", "nomic-bert");
		g.addUInt32("nomic-bert.block_count", LAYERS);
		g.addUInt32("nomic-bert.embedding_length", H);
		g.addUInt32("nomic-bert.attention.head_count", HEADS);
		g.addUInt32("nomic-bert.feed_forward_length", FF);
		g.addFloat32("nomic-bert.attention.layer_norm_epsilon", EPS);
		g.addUInt32("nomic-bert.context_length", 32);
		g.addUInt32("nomic-bert.pooling_type", 1);
		g.addFloat32("nomic-bert.rope.freq_base", THETA);
		g.addUInt32("tokenizer.ggml.token_type_count", 2);
		for (Map.Entry<String, Object[]> e : tensors.entrySet())
			g.addTensor(e.getKey(), 0, (long[]) e.getValue()[0], f32((float[]) e.getValue()[1]));
		Path out = dir.resolve("tiny-nomic.gguf");
		Files.write(out, g.build());
		return out;
	}

	@Test
	@DisplayName("final states match the double-precision nomic-bert reference")
	void matchesReference() throws IOException {
		Map<String, Object[]> t = tensors(7);
		TextEncoder enc = TextEncoders.load(write(dir, t));
		assertThat(enc).isInstanceOf(NomicBertEncoderHandler.class);
		int[] ids = { 2, 7, 11, 3, 19, 0, 5, 9, 14 };
		float[][] got = enc.encode(ids);
		double[][] want = reference(t, ids);
		double maxErr = 0;
		for (int i = 0; i < ids.length; i++)
			for (int c = 0; c < H; c++)
				maxErr = Math.max(maxErr, Math.abs(got[i][c] - want[i][c]));
		assertThat(maxErr).isLessThan(1e-4);
	}

	@Test
	@DisplayName("a batch of inputs gives each input exactly what it gets alone")
	void batchEqualsSingle() throws IOException {
		TextEncoder enc = TextEncoders.load(write(dir, tensors(3)));
		java.util.List<int[]> inputs = java.util.List.of(new int[] { 2, 7, 11 }, new int[] { 5 },
				new int[] { 19, 0, 5, 9, 14, 3, 1, 8 }, new int[] { 4, 4 });
		java.util.List<float[][]> batch = enc.encodeBatch(inputs);
		assertThat(batch).hasSize(inputs.size());
		for (int b = 0; b < inputs.size(); b++) {
			float[][] alone = enc.encode(inputs.get(b));
			assertThat(batch.get(b).length).isEqualTo(alone.length);
			for (int i = 0; i < alone.length; i++)
				assertThat(batch.get(b)[i]).as("input " + b + " row " + i).containsExactly(alone[i]);
		}
	}

	static double[][] reference(Map<String, Object[]> t, int[] ids) {
		int n = ids.length, hd = H / HEADS;
		float[] tok = w(t, "token_embd.weight"), typ = w(t, "token_types.weight");
		double[][] x = new double[n][H];
		for (int i = 0; i < n; i++)
			for (int c = 0; c < H; c++)
				x[i][c] = tok[ids[i] * H + c] + typ[c];
		x = ln(x, w(t, "token_embd_norm.weight"), w(t, "token_embd_norm.bias"));
		for (int l = 0; l < LAYERS; l++) {
			String p = "blk." + l + ".";
			double[][] qkv = lin(x, t, p + "attn_qkv", H, 3 * H);
			double[][] q = new double[n][H], k = new double[n][H], v = new double[n][H];
			for (int i = 0; i < n; i++) {
				System.arraycopy(qkv[i], 0, q[i], 0, H);
				System.arraycopy(qkv[i], H, k[i], 0, H);
				System.arraycopy(qkv[i], 2 * H, v[i], 0, H);
				rotate(q[i], i, hd);
				rotate(k[i], i, hd);
			}
			x = ln(add(x, lin(attend(q, k, v, n, hd), t, p + "attn_output", H, H)), w(t, p + "attn_output_norm.weight"),
					w(t, p + "attn_output_norm.bias"));
			double[][] g = lin(x, t, p + "ffn_gate", H, FF), u = lin(x, t, p + "ffn_up", H, FF);
			for (int i = 0; i < n; i++)
				for (int c = 0; c < FF; c++)
					u[i][c] *= g[i][c] / (1 + Math.exp(-g[i][c]));
			x = ln(add(x, lin(u, t, p + "ffn_down", FF, H)), w(t, p + "layer_output_norm.weight"),
					w(t, p + "layer_output_norm.bias"));
		}
		return x;
	}

	/** Split-half rotation of each head at position {@code pos}. */
	private static void rotate(double[] row, int pos, int hd) {
		int half = hd / 2;
		for (int h = 0; h < HEADS; h++)
			for (int j = 0; j < half; j++) {
				double ang = pos * Math.pow(THETA, -2.0 * j / hd);
				int a = h * hd + j, b = a + half;
				double x0 = row[a], x1 = row[b];
				row[a] = x0 * Math.cos(ang) - x1 * Math.sin(ang);
				row[b] = x0 * Math.sin(ang) + x1 * Math.cos(ang);
			}
	}
}
