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
import java.nio.file.Path;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link EncoderConfig}: what an encoder file must declare, and every refusal names the key at fault. */
@DisplayName("EncoderConfig")
class EncoderConfigTest {

	@TempDir
	Path dir;

	private static Map<String, Object> bert() {
		return MetadataOnlyGguf.keys("general.architecture", "bert", "bert.block_count", 6, "bert.embedding_length",
				384, "bert.attention.head_count", 12, "bert.feed_forward_length", 1536,
				"bert.attention.layer_norm_epsilon", 1e-12f, "bert.context_length", 512, "bert.attention.causal",
				false, "bert.pooling_type", 1, "tokenizer.ggml.token_type_count", 2);
	}

	private EncoderConfig read(Map<String, Object> meta) throws IOException {
		Path p = MetadataOnlyGguf.write(dir, "enc.gguf", meta);
		try (GgufReader r = GgufReader.open(p)) {
			return EncoderConfig.from(r);
		}
	}

	@Test
	@DisplayName("a bert file: shape, epsilon, context, pooling from the file, no RoPE")
	void readsBert() throws IOException {
		EncoderConfig c = read(bert());
		assertThat(c.architecture()).isEqualTo("bert");
		assertThat(c.layers()).isEqualTo(6);
		assertThat(c.width()).isEqualTo(384);
		assertThat(c.heads()).isEqualTo(12);
		assertThat(c.headDim()).isEqualTo(32);
		assertThat(c.feedForward()).isEqualTo(1536);
		assertThat(c.layerNormEps()).isEqualTo(1e-12f);
		assertThat(c.contextLength()).isEqualTo(512);
		assertThat(c.pooling()).isEqualTo(PoolingMode.MEAN);
		assertThat(c.tokenTypes()).isEqualTo(2);
		assertThat(c.ropeBase()).isZero();
	}

	@Test
	@DisplayName("a nomic-bert file reads its RoPE base; pooling 2 is CLS")
	void readsNomicAndCls() throws IOException {
		Map<String, Object> m = MetadataOnlyGguf.keys("general.architecture", "nomic-bert",
				"nomic-bert.block_count", 12, "nomic-bert.embedding_length", 768, "nomic-bert.attention.head_count",
				12, "nomic-bert.feed_forward_length", 3072, "nomic-bert.attention.layer_norm_epsilon", 1e-12f,
				"nomic-bert.context_length", 2048, "nomic-bert.attention.causal", false, "nomic-bert.pooling_type", 2,
				"nomic-bert.rope.freq_base", 1000f, "tokenizer.ggml.token_type_count", 2);
		EncoderConfig c = read(m);
		assertThat(c.ropeBase()).isEqualTo(1000f);
		assertThat(c.pooling()).isEqualTo(PoolingMode.CLS);
	}

	@Test
	@DisplayName("a causal encoder is refused")
	void refusesCausal() {
		Map<String, Object> m = bert();
		m.put("bert.attention.causal", true);
		assertThatThrownBy(() -> read(m)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("bert.attention.causal");
	}

	@Test
	@DisplayName("pooling types other than mean (1) and cls (2) are refused, naming the value")
	void refusesUnknownPooling() {
		for (int type : new int[] { 0, 3, 4, 7 }) {
			Map<String, Object> m = bert();
			m.put("bert.pooling_type", type);
			assertThatThrownBy(() -> read(m)).isInstanceOf(UnsupportedModelException.class)
					.hasMessageContaining("bert.pooling_type").hasMessageContaining(String.valueOf(type));
		}
	}

	@Test
	@DisplayName("a missing shape key is refused by name")
	void refusesMissingKey() {
		Map<String, Object> m = bert();
		m.remove("bert.feed_forward_length");
		assertThatThrownBy(() -> read(m)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("bert.feed_forward_length");
	}

	@Test
	@DisplayName("a head count that does not divide the width is refused")
	void refusesUnevenHeads() {
		Map<String, Object> m = bert();
		m.put("bert.attention.head_count", 7);
		assertThatThrownBy(() -> read(m)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("head_count");
	}

	/** A gte (`new`) file: metadata plus the rerank head it needs to be accepted (no booleans: non-causal by default). */
	private EncoderConfig readGte(Map<String, Object> meta) throws IOException {
		SyntheticGguf g = new SyntheticGguf();
		meta.forEach((k, v) -> { if (!(v instanceof Boolean)) g.meta(k, v); });
		Path p = g.tensor("cls.output.weight", SyntheticGguf.F32, new float[384], 384).write(dir.resolve("gte.gguf"));
		try (GgufReader r = GgufReader.open(p)) {
			return EncoderConfig.from(r);
		}
	}

	private static Map<String, Object> gte() {
		Map<String, Object> n = new java.util.LinkedHashMap<>();
		bert().forEach((k, v) -> n.put(k.replace("bert.", "new."), v));
		n.put("general.architecture", "new");
		n.put("new.rope.freq_base", 160000f);
		n.put("new.pooling_type", 2);
		return n;
	}

	@Test
	@DisplayName("a new (gte) file with linear RoPE scaling reads its factor; no scaling key is factor 1")
	void readsLinearRopeScale() throws IOException {
		assertThat(readGte(gte()).ropeScale()).isEqualTo(1f);
		Map<String, Object> m = gte();
		m.put("new.rope.scaling.type", "linear");
		m.put("new.rope.scaling.factor", 1.0671405f);
		EncoderConfig c = readGte(m);
		assertThat(c.ropeBase()).isEqualTo(160000f);
		assertThat(c.ropeScale()).isEqualTo(1.0671405f);
	}

	/** The public gte files' rotary keys: a folded base, linear scaling, no factor. */
	private static Map<String, Object> publicGte() {
		Map<String, Object> m = gte();
		m.put("new.rope.freq_base", 165369.25f);
		m.put("new.rope.scaling.type", "linear");
		return m;
	}

	@Test
	@DisplayName("the public gte files are corrected at load by default: the published base and linear factor")
	void correctsPublicGteByDefault() throws IOException {
		EncoderConfig c = readGte(publicGte());
		assertThat(c.ropeBase()).isEqualTo(160000f);
		assertThat(c.ropeScale()).isEqualTo((float) 1.0671404006768237);
	}

	@Test
	@DisplayName("--ggufRopeFix false refuses the public gte files, naming the factor key and the flag")
	void refusesPublicGteWithoutFix() {
		System.setProperty(GgufRopeFix.PROPERTY, "false");
		try {
			assertThatThrownBy(() -> readGte(publicGte())).isInstanceOf(UnsupportedModelException.class)
					.hasMessageContaining("new.rope.scaling.factor").hasMessageContaining("--ggufRopeFix true");
		} finally {
			System.clearProperty(GgufRopeFix.PROPERTY);
		}
	}

	@Test
	@DisplayName("linear scaling without a factor on any other base matches no known defect and is refused")
	void refusesUnknownLinearWithoutFactor() {
		Map<String, Object> m = publicGte();
		m.put("new.rope.freq_base", 165369.5f);
		assertThatThrownBy(() -> readGte(m)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("new.rope.scaling.factor").hasMessageNotContaining("--ggufRopeFix");
	}

	@Test
	@DisplayName("--ggufRopeFix accepts true and false (blank is true) and refuses anything else, naming the flag")
	void parsesFlag() {
		assertThat(GgufRopeFix.parse(null)).isTrue();
		assertThat(GgufRopeFix.parse(" TRUE ")).isTrue();
		assertThat(GgufRopeFix.parse("false")).isFalse();
		assertThatThrownBy(() -> GgufRopeFix.parse("yes")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("--ggufRopeFix");
	}

	@Test
	@DisplayName("a tensor shape check ignores trailing dimensions of 1, and only those")
	void shapeIgnoresTrailingOnes() throws IOException {
		Path p = new SyntheticGguf().meta("general.architecture", "new")
				.tensor("token_types.weight", SyntheticGguf.F32, new float[4], 4).write(dir.resolve("t.gguf"));
		try (GgufReader r = GgufReader.open(p)) {
			EncoderConfig.requireTensor(r, "token_types.weight", 4, 1);
			EncoderConfig.requireTensor(r, "token_types.weight", 4);
			assertThatThrownBy(() -> EncoderConfig.requireTensor(r, "token_types.weight", 4, 2))
					.isInstanceOf(UnsupportedModelException.class).hasMessageContaining("[4]");
		}
	}

	@Test
	@DisplayName("nomic-bert without a RoPE base is refused")
	void refusesNomicWithoutRope() {
		Map<String, Object> m = bert();
		Map<String, Object> n = new java.util.LinkedHashMap<>();
		m.forEach((k, v) -> n.put(k.replace("bert.", "nomic-bert."), v));
		n.put("general.architecture", "nomic-bert");
		assertThatThrownBy(() -> read(n)).isInstanceOf(UnsupportedModelException.class)
				.hasMessageContaining("nomic-bert.rope.freq_base");
	}
}
