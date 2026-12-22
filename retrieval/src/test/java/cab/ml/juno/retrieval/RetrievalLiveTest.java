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
package cab.ml.juno.retrieval;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.Test;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;

/**
 * The adapters on the model store's models (downloaded and verified when missing): run with {@code -Plive}. Prefixes
 * reach the model, vectors are unit length, the automatic mode finds a code first, and a reranker's refusal names the
 * passage.
 */
@DisplayName("Retrieval on the store models")
class RetrievalLiveTest {

	static final List<Passage> CORPUS = List.of(
			new Passage("errors.md#adapter-missing", "errors.md",
					"Adapter missing. ERR_4021 means the adapter file named in the request is not loaded on this server."),
			new Passage("errors.md#timeouts", "errors.md",
					"Timeouts. A request that waits longer than the configured limit is cancelled and answers 504."),
			new Passage("billing.md#refunds", "billing.md", "Refunds. We refund within 30 days of the purchase."));

	private static JunoPlayer open(SupportedModel m) throws Exception {
		ModelStore store = ModelStore.open();
		return JunoPlayer.builder(store.ensure(m, System.out)).build();
	}

	private static double norm(float[] v) {
		return Math.sqrt(Vectors.dot(v, v));
	}

	@ParameterizedTest
	@ValueSource(strings = { "all-minilm-l6-v2", "nomic-embed-text-v1.5" })
	@DisplayName("the store entry's prefixes reach the model; vectors are unit length; AUTO finds the code first")
	void embedder(String id) throws Exception {
		SupportedModel entry = ModelStore.open().catalog().byId(id);
		try (JunoPlayer player = open(entry)) {
			PlayerEmbedder e = PlayerEmbedder.of(entry, player);
			String q = "What does ERR_4021 mean?";
			String qp = entry.queryPrefix() == null ? "" : entry.queryPrefix();
			String dp = entry.documentPrefix() == null ? "" : entry.documentPrefix();
			// the encoder sums in parallel, so the same text twice differs in the last bits: compare by cosine
			assertThat(Vectors.dot(e.embedQuery(q), e.embedRaw(qp + q))).isGreaterThan(0.99999);
			assertThat(Vectors.dot(e.embedDocument(q), e.embedRaw(dp + q))).isGreaterThan(0.99999);
			if (!qp.isEmpty())
				assertThat(Vectors.dot(e.embedQuery(q), e.embedRaw(q))).isLessThan(0.99999);
			assertThat(norm(e.embedQuery(q))).isCloseTo(1.0, within(1e-3));
			Retriever r = Retriever.builder(e).build();
			CORPUS.forEach(r::add);
			assertThat(r.search(q).get(0).passage().id()).isEqualTo("errors.md#adapter-missing");
		}
	}

	@Test
	@DisplayName("a reranker reads query and passage together: a pair over its input is refused naming the passage")
	void rerankerRefusalNamesThePassage() throws Exception {
		SupportedModel entry = ModelStore.open().catalog().byId("bge-reranker-base");
		try (JunoPlayer player = open(entry)) {
			PlayerReranker rr = PlayerReranker.of(player);
			List<Hit> ok = rr.rerank("refund", List.of(new Hit(CORPUS.get(2), 0), new Hit(CORPUS.get(0), 0)));
			assertThat(ok.get(0).passage().id()).isEqualTo("billing.md#refunds");
			Passage huge = new Passage("huge.md#all", "huge.md", "word ".repeat(2000));
			assertThatThrownBy(() -> rr.rerank("refund", List.of(new Hit(CORPUS.get(2), 0), new Hit(huge, 0))))
					.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("huge.md#all");
			assertThatThrownBy(() -> PlayerEmbedder.raw(player)).isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining("reranker");
		}
	}
}
