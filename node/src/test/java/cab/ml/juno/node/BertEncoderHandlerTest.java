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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link BertEncoderHandler} on a 2-layer synthetic {@code bert} file (F32 weights, dims innermost first as
 * real files store them) against a double-precision reference written from the BERT definition in this test.
 */
@DisplayName("BertEncoderHandler")
class BertEncoderHandlerTest {

	static final int H = 8, HEADS = 2, FF = 16, VOCAB = 20, CTX = 16, LAYERS = 2;
	static final float EPS = 1e-12f;

	@TempDir
	Path dir;

	/** Name -> {dims..., data}; insertion order is file order. */
	static Map<String, Object[]> tensors(long seed) {
		Map<String, Object[]> t = new LinkedHashMap<>();
		Random rnd = new Random(seed);
		t.put("token_embd.weight", new Object[] { new long[] { H, VOCAB }, gauss(rnd, H * VOCAB, 1.0) });
		t.put("position_embd.weight", new Object[] { new long[] { H, CTX }, gauss(rnd, H * CTX, 0.5) });
		t.put("token_types.weight", new Object[] { new long[] { H, 2 }, gauss(rnd, H * 2, 0.5) });
		t.put("token_embd_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
		t.put("token_embd_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
		for (int l = 0; l < LAYERS; l++) {
			String p = "blk." + l + ".";
			for (String w : new String[] { "attn_q", "attn_k", "attn_v", "attn_output" }) {
				t.put(p + w + ".weight", new Object[] { new long[] { H, H }, gauss(rnd, H * H, 0.4) });
				t.put(p + w + ".bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
			}
			t.put(p + "attn_output_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
			t.put(p + "attn_output_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
			t.put(p + "ffn_up.weight", new Object[] { new long[] { H, FF }, gauss(rnd, H * FF, 0.4) });
			t.put(p + "ffn_up.bias", new Object[] { new long[] { FF }, gauss(rnd, FF, 0.1) });
			t.put(p + "ffn_down.weight", new Object[] { new long[] { FF, H }, gauss(rnd, FF * H, 0.3) });
			t.put(p + "ffn_down.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
			t.put(p + "layer_output_norm.weight", new Object[] { new long[] { H }, around1(rnd, H) });
			t.put(p + "layer_output_norm.bias", new Object[] { new long[] { H }, gauss(rnd, H, 0.1) });
		}
		return t;
	}

	static Path write(Path dir, Map<String, Object[]> tensors) throws IOException {
		Phi3TransformerHandlerTest.GgufAssembler g = new Phi3TransformerHandlerTest.GgufAssembler();
		g.addString("general.architecture", "bert");
		g.addUInt32("bert.block_count", LAYERS);
		g.addUInt32("bert.embedding_length", H);
		g.addUInt32("bert.attention.head_count", HEADS);
		g.addUInt32("bert.feed_forward_length", FF);
		g.addFloat32("bert.attention.layer_norm_epsilon", EPS);
		g.addUInt32("bert.context_length", CTX);
		g.addUInt32("bert.pooling_type", 1);
		g.addUInt32("tokenizer.ggml.token_type_count", 2);
		for (Map.Entry<String, Object[]> e : tensors.entrySet())
			g.addTensor(e.getKey(), 0, (long[]) e.getValue()[0], f32((float[]) e.getValue()[1]));
		Path out = dir.resolve("tiny-bert.gguf");
		Files.write(out, g.build());
		return out;
	}

	@Test
	@DisplayName("final states match the double-precision BERT reference")
	void matchesReference() throws IOException {
		Map<String, Object[]> t = tensors(42);
		TextEncoder enc = TextEncoders.load(write(dir, t));
		assertThat(enc.config().pooling()).isEqualTo(PoolingMode.MEAN);
		int[] ids = { 2, 7, 11, 3, 19, 0, 5 };
		float[][] got = enc.encode(ids);
		double[][] want = reference(t, ids);
		assertThat(got.length).isEqualTo(ids.length);
		double maxErr = 0;
		for (int i = 0; i < ids.length; i++)
			for (int c = 0; c < H; c++)
				maxErr = Math.max(maxErr, Math.abs(got[i][c] - want[i][c]));
		assertThat(maxErr).isLessThan(1e-4);
	}

	@Test
	@DisplayName("a tensor whose shape does not match the config is refused by name")
	void refusesWrongShape() throws IOException {
		Map<String, Object[]> t = tensors(1);
		t.put("blk.1.ffn_up.weight", new Object[] { new long[] { H, FF / 2 }, new float[H * FF / 2] });
		Path p = write(dir, t);
		assertThatThrownBy(() -> TextEncoders.load(p)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("blk.1.ffn_up.weight");
	}

	@Test
	@DisplayName("a missing tensor is refused by name")
	void refusesMissingTensor() throws IOException {
		Map<String, Object[]> t = tensors(1);
		t.remove("blk.0.attn_k.bias");
		Path p = write(dir, t);
		assertThatThrownBy(() -> TextEncoders.load(p)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("blk.0.attn_k.bias");
	}

	@Test
	@DisplayName("inputs longer than the context, or with ids outside the vocabulary, are refused")
	void refusesBadInput() throws IOException {
		TextEncoder enc = TextEncoders.load(write(dir, tensors(1)));
		assertThatThrownBy(() -> enc.encode(new int[CTX + 1])).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining(String.valueOf(CTX));
		assertThatThrownBy(() -> enc.encode(new int[] { VOCAB })).isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> enc.encode(new int[0])).isInstanceOf(IllegalArgumentException.class);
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

	// ── reference ─────────────────────────────────────────────────────────────

	static double[][] reference(Map<String, Object[]> t, int[] ids) {
		int n = ids.length;
		double[][] x = new double[n][H];
		float[] tok = w(t, "token_embd.weight"), pos = w(t, "position_embd.weight"), typ = w(t, "token_types.weight");
		for (int i = 0; i < n; i++)
			for (int c = 0; c < H; c++)
				x[i][c] = tok[ids[i] * H + c] + typ[c] + pos[i * H + c];
		x = ln(x, w(t, "token_embd_norm.weight"), w(t, "token_embd_norm.bias"));
		int hd = H / HEADS;
		for (int l = 0; l < LAYERS; l++) {
			String p = "blk." + l + ".";
			double[][] q = lin(x, t, p + "attn_q", H, H), k = lin(x, t, p + "attn_k", H, H), v = lin(x, t, p + "attn_v", H, H);
			double[][] a = attend(q, k, v, n, hd);
			x = ln(add(x, lin(a, t, p + "attn_output", H, H)), w(t, p + "attn_output_norm.weight"),
					w(t, p + "attn_output_norm.bias"));
			double[][] u = lin(x, t, p + "ffn_up", H, FF);
			for (double[] row : u)
				for (int c = 0; c < FF; c++)
					row[c] = EncoderGelu.configured() == EncoderGelu.Mode.EXACT // the form the handler was told to compute
							? 0.5 * row[c] * (1 + GteEncoderHandler.erf(row[c] / Math.sqrt(2)))
							: 0.5 * row[c] * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (row[c] + 0.044715 * Math.pow(row[c], 3))));
			x = ln(add(x, lin(u, t, p + "ffn_down", FF, H)), w(t, p + "layer_output_norm.weight"),
					w(t, p + "layer_output_norm.bias"));
		}
		return x;
	}

	static double[][] attend(double[][] q, double[][] k, double[][] v, int n, int hd) {
		double[][] a = new double[n][H];
		for (int h = 0; h < HEADS; h++)
				for (int i = 0; i < n; i++) {
					double[] s = new double[n];
					double max = Double.NEGATIVE_INFINITY, sum = 0;
					for (int j = 0; j < n; j++) {
						for (int d = 0; d < hd; d++)
							s[j] += q[i][h * hd + d] * k[j][h * hd + d];
						s[j] /= Math.sqrt(hd);
						max = Math.max(max, s[j]);
					}
					for (int j = 0; j < n; j++)
						sum += (s[j] = Math.exp(s[j] - max));
					for (int j = 0; j < n; j++)
						for (int d = 0; d < hd; d++)
							a[i][h * hd + d] += s[j] / sum * v[j][h * hd + d];
				}
		return a;
	}

	static double[][] lin(double[][] x, Map<String, Object[]> t, String name, int in, int out) {
		float[] wt = w(t, name + ".weight"), b = t.containsKey(name + ".bias") ? w(t, name + ".bias") : new float[out];
		double[][] y = new double[x.length][out];
		for (int i = 0; i < x.length; i++)
			for (int r = 0; r < out; r++) {
				double s = b[r];
				for (int c = 0; c < in; c++)
					s += (double) wt[r * in + c] * x[i][c];
				y[i][r] = s;
			}
		return y;
	}

	static double[][] add(double[][] a, double[][] b) {
		for (int i = 0; i < a.length; i++)
			for (int c = 0; c < a[i].length; c++)
				a[i][c] += b[i][c];
		return a;
	}

	static double[][] ln(double[][] x, float[] g, float[] b) {
		double[][] y = new double[x.length][];
		for (int i = 0; i < x.length; i++) {
			double mean = 0, var = 0;
			for (double v : x[i])
				mean += v;
			mean /= x[i].length;
			for (double v : x[i])
				var += (v - mean) * (v - mean);
			var /= x[i].length;
			y[i] = new double[x[i].length];
			for (int c = 0; c < x[i].length; c++)
				y[i][c] = (x[i][c] - mean) / Math.sqrt(var + EPS) * g[c] + b[c];
		}
		return y;
	}

	static float[] w(Map<String, Object[]> t, String name) {
		return (float[]) t.get(name)[1];
	}

	static float[] gauss(Random rnd, int n, double sd) {
		float[] f = new float[n];
		for (int i = 0; i < n; i++)
			f[i] = (float) (rnd.nextGaussian() * sd);
		return f;
	}

	static float[] around1(Random rnd, int n) {
		float[] f = gauss(rnd, n, 0.1);
		for (int i = 0; i < n; i++)
			f[i] += 1f;
		return f;
	}

	static byte[] f32(float[] f) {
		ByteBuffer bb = ByteBuffer.allocate(f.length * 4).order(ByteOrder.LITTLE_ENDIAN);
		for (float v : f)
			bb.putFloat(v);
		return bb.array();
	}
}
