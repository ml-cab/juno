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

import static cab.ml.juno.node.BertEncoderHandlerTest.H;
import static cab.ml.juno.node.BertEncoderHandlerTest.LAYERS;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link RerankEncoder} on synthetic cross-encoder files built from {@link BertEncoderHandlerTest}'s 2-layer
 * {@code bert} weights, XLM-RoBERTa style (one token type stored as {@code [width]}, no pooling type), plus a
 * classification head; scores against a double-precision reference.
 */
@DisplayName("RerankEncoder")
class RerankEncoderTest {

	@TempDir
	Path dir;

	/** The encoder weights with a one-row token-type table and a head: cls dense (optional) and cls.output. */
	static Map<String, Object[]> rerankTensors(long seed, boolean dense) {
		Map<String, Object[]> t = BertEncoderHandlerTest.tensors(seed);
		Random rnd = new Random(seed + 100);
		t.put("token_types.weight", new Object[] { new long[] { H }, BertEncoderHandlerTest.gauss(rnd, H, 0.5) });
		if (dense) {
			t.put("cls.weight", new Object[] { new long[] { H, H }, BertEncoderHandlerTest.gauss(rnd, H * H, 0.4) });
			t.put("cls.bias", new Object[] { new long[] { H }, BertEncoderHandlerTest.gauss(rnd, H, 0.1) });
		}
		t.put("cls.output.weight", new Object[] { new long[] { H }, BertEncoderHandlerTest.gauss(rnd, H, 0.5) });
		t.put("cls.output.bias", new Object[] { new long[] { 1 }, new float[] { 0.25f } });
		return t;
	}

	/** The same weights with each layer's Q, K and V stored as one attn_qkv (rows Q|K|V). */
	static Map<String, Object[]> fused(Map<String, Object[]> t) {
		Map<String, Object[]> f = new java.util.LinkedHashMap<>(t);
		for (int l = 0; l < LAYERS; l++) {
			String p = "blk." + l + ".";
			float[] w = new float[3 * H * H], b = new float[3 * H];
			String[] parts = { "attn_q", "attn_k", "attn_v" };
			for (int i = 0; i < 3; i++) {
				System.arraycopy(BertEncoderHandlerTest.w(t, p + parts[i] + ".weight"), 0, w, i * H * H, H * H);
				System.arraycopy(BertEncoderHandlerTest.w(t, p + parts[i] + ".bias"), 0, b, i * H, H);
				f.remove(p + parts[i] + ".weight");
				f.remove(p + parts[i] + ".bias");
			}
			f.put(p + "attn_qkv.weight", new Object[] { new long[] { H, 3 * H }, w });
			f.put(p + "attn_qkv.bias", new Object[] { new long[] { 3 * H }, b });
		}
		return f;
	}

	static Path write(Path dir, String name, Map<String, Object[]> tensors) throws IOException {
		Phi3TransformerHandlerTest.GgufAssembler g = new Phi3TransformerHandlerTest.GgufAssembler();
		g.addString("general.architecture", "bert");
		g.addUInt32("bert.block_count", LAYERS);
		g.addUInt32("bert.embedding_length", H);
		g.addUInt32("bert.attention.head_count", BertEncoderHandlerTest.HEADS);
		g.addUInt32("bert.feed_forward_length", BertEncoderHandlerTest.FF);
		g.addFloat32("bert.attention.layer_norm_epsilon", BertEncoderHandlerTest.EPS);
		g.addUInt32("bert.context_length", BertEncoderHandlerTest.CTX);
		g.addUInt32("tokenizer.ggml.token_type_count", 1);
		for (Map.Entry<String, Object[]> e : tensors.entrySet())
			g.addTensor(e.getKey(), 0, (long[]) e.getValue()[0], BertEncoderHandlerTest.f32((float[]) e.getValue()[1]));
		Path out = dir.resolve(name + ".gguf");
		Files.write(out, g.build());
		return out;
	}

	/** Head over the reference's first-token state, in double. */
	static double referenceScore(Map<String, Object[]> t, int[] ids) {
		double[] x0 = BertEncoderHandlerTest.reference(t, ids)[0];
		double[] c = x0;
		if (t.containsKey("cls.weight")) {
			float[] w = BertEncoderHandlerTest.w(t, "cls.weight"), b = BertEncoderHandlerTest.w(t, "cls.bias");
			c = new double[H];
			for (int o = 0; o < H; o++) {
				double acc = b[o];
				for (int i = 0; i < H; i++)
					acc += w[o * H + i] * x0[i];
				c[o] = Math.tanh(acc);
			}
		}
		float[] wo = BertEncoderHandlerTest.w(t, "cls.output.weight");
		double s = BertEncoderHandlerTest.w(t, "cls.output.bias")[0];
		for (int i = 0; i < H; i++)
			s += wo[i] * c[i];
		return s;
	}

	static final List<int[]> PAIRS = List.of(new int[] { 0, 7, 11, 2, 2, 19, 5, 2 }, new int[] { 0, 3, 2, 2, 9, 2 },
			new int[] { 0, 2, 2, 14, 1, 8, 2 });

	@Test
	@DisplayName("scores match the double-precision reference, with and without the dense layer")
	void matchesReference() throws IOException {
		for (boolean dense : new boolean[] { true, false }) {
			Map<String, Object[]> t = rerankTensors(42, dense);
			RerankEncoder rr = RerankEncoder.load(write(dir, "rr-" + dense, t));
			assertThat(rr.config().pooling()).isEqualTo(PoolingMode.CLS);
			float[] got = rr.score(PAIRS);
			for (int i = 0; i < PAIRS.size(); i++)
				assertThat((double) got[i]).as("dense " + dense + " pair " + i)
						.isCloseTo(referenceScore(t, PAIRS.get(i)), org.assertj.core.data.Offset.offset(1e-4));
		}
	}

	@Test
	@DisplayName("fused attn_qkv gives the scores of separate Q, K, V")
	void fusedQkvEqualsSeparate() throws IOException {
		Map<String, Object[]> t = rerankTensors(7, true);
		float[] separate = RerankEncoder.load(write(dir, "sep", t)).score(PAIRS);
		float[] fusedScores = RerankEncoder.load(write(dir, "fused", fused(t))).score(PAIRS);
		for (int i = 0; i < PAIRS.size(); i++) {
			assertThat(fusedScores[i]).isCloseTo(separate[i], org.assertj.core.data.Offset.offset(1e-5f));
			assertThat((double) fusedScores[i]).isCloseTo(referenceScore(t, PAIRS.get(i)),
					org.assertj.core.data.Offset.offset(1e-4));
		}
	}

	@Test
	@DisplayName("a batch scores each pair as it scores alone")
	void batchEqualsAlone() throws IOException {
		RerankEncoder rr = RerankEncoder.load(write(dir, "rr", rerankTensors(3, true)));
		float[] batch = rr.score(PAIRS);
		for (int i = 0; i < PAIRS.size(); i++)
			assertThat(rr.score(List.of(PAIRS.get(i)))[0]).isEqualTo(batch[i]);
	}

	@Test
	@DisplayName("an embedding file is not a reranker, and a reranker is not an embedding model")
	void refusesTheOtherKind() throws IOException {
		Path embedding = BertEncoderHandlerTest.write(dir, BertEncoderHandlerTest.tensors(1));
		assertThatThrownBy(() -> RerankEncoder.load(embedding)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("cls.output.weight");
		Path reranker = write(dir, "rr", rerankTensors(1, true));
		assertThatThrownBy(() -> TextEncoders.load(reranker)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("reranker");
	}

	@Test
	@DisplayName("a head with more than one output, or a missing head bias, is refused by name")
	void refusesBadHead() throws IOException {
		Map<String, Object[]> two = rerankTensors(1, true);
		two.put("cls.output.weight", new Object[] { new long[] { H, 2 }, new float[2 * H] });
		Path p2 = write(dir, "two", two);
		assertThatThrownBy(() -> RerankEncoder.load(p2)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("cls.output.weight");
		Map<String, Object[]> noBias = rerankTensors(1, true);
		noBias.remove("cls.output.bias");
		Path pb = write(dir, "nobias", noBias);
		assertThatThrownBy(() -> RerankEncoder.load(pb)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("cls.output.bias");
	}
}
