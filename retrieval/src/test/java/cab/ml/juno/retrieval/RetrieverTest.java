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

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Retriever: modes, prefixes, delete, refusals")
class RetrieverTest {

	/** Vectors by keyword: texts with "cache" point east, others north; records what it was asked. */
	static final class StubEmbedder implements Embedder {
		final List<String> queries = new ArrayList<>();
		final List<String> documents = new ArrayList<>();

		@Override
		public String modelId() {
			return "stub";
		}

		private static float[] of(String text) {
			return text.contains("cache") ? new float[] { 1, 0 } : new float[] { 0, 1 };
		}

		@Override
		public float[] embedQuery(String text) {
			queries.add(text);
			return of(text);
		}

		@Override
		public float[] embedDocument(String text) {
			if (text.contains("TOO LONG"))
				throw new IllegalArgumentException("The text has 900 tokens; stub reads at most 512");
			documents.add(text);
			return of(text);
		}

		@Override
		public float[] embedRaw(String text) {
			return of(text);
		}
	}

	private static Retriever filled(StubEmbedder e, RetrieverOptions options, Reranker reranker) {
		Retriever.Builder b = Retriever.builder(e).options(options);
		if (reranker != null)
			b.reranker(reranker);
		Retriever r = b.build();
		r.add(new Passage("kv", "f", "The cache keeps keys and values between turns."));
		r.add(new Passage("flag", "f", "Set --max-choices to limit answers."));
		r.add(new Passage("gpu", "f", "Layers can run on the device."));
		return r;
	}

	private static List<String> ids(List<Hit> hits) {
		return hits.stream().map(h -> h.passage().id()).toList();
	}

	@Test
	@DisplayName("documents go through embedDocument, queries through embedQuery")
	void prefixesByRole() {
		StubEmbedder e = new StubEmbedder();
		Retriever r = filled(e, RetrieverOptions.defaults(), null);
		r.search("why is the cache fast");
		assertThat(e.documents).hasSize(3);
		assertThat(e.queries).containsExactly("why is the cache fast");
	}

	@Test
	@DisplayName("VECTOR uses the vectors only, KEYWORD the words only")
	void vectorAndKeyword() {
		StubEmbedder e = new StubEmbedder();
		Retriever vector = filled(e, RetrieverOptions.defaults().withMode(Mode.VECTOR), null);
		assertThat(ids(vector.search("cache"))).first().isEqualTo("kv");
		Retriever keyword = filled(new StubEmbedder(), RetrieverOptions.defaults().withMode(Mode.KEYWORD), null);
		assertThat(ids(keyword.search("--max-choices"))).containsExactly("flag");
	}

	@Test
	@DisplayName("AUTO adds keywords only when the query holds an identifier")
	void auto() {
		assertThat(RetrieverOptions.defaults().mode()).isEqualTo(Mode.AUTO);
		Retriever auto = filled(new StubEmbedder(), RetrieverOptions.defaults(), null);
		Retriever vector = filled(new StubEmbedder(), RetrieverOptions.defaults().withMode(Mode.VECTOR), null);
		Retriever hybrid = filled(new StubEmbedder(), RetrieverOptions.defaults().withMode(Mode.HYBRID), null);
		String prose = "how many answers can I get";
		String identifier = "what does --max-choices limit";
		assertThat(auto.search(prose)).isEqualTo(vector.search(prose));
		assertThat(auto.search(identifier)).isEqualTo(hybrid.search(identifier));
		assertThat(hybrid.search(identifier)).isNotEqualTo(vector.search(identifier));
	}

	@Test
	@DisplayName("a reranker's order is fused with the mode's order, and keep cuts the result")
	void rerankAndKeep() {
		Reranker reverse = (q, hits) -> {
			List<Hit> out = new ArrayList<>(hits);
			java.util.Collections.reverse(out);
			return out;
		};
		Retriever r = filled(new StubEmbedder(), RetrieverOptions.defaults().withMode(Mode.VECTOR).withKeep(2), reverse);
		assertThat(r.search("cache")).hasSize(2);
	}

	@Test
	@DisplayName("delete reaches both indexes")
	void delete() {
		Retriever r = filled(new StubEmbedder(), RetrieverOptions.defaults().withMode(Mode.HYBRID), null);
		assertThat(r.delete("flag")).isTrue();
		assertThat(ids(r.search("--max-choices"))).doesNotContain("flag");
		assertThat(r.size()).isEqualTo(2);
		assertThat(r.delete("flag")).isFalse();
	}

	@Test
	@DisplayName("a passage the model refuses is refused with its id, and nothing of it is indexed")
	void tooLong() {
		Retriever r = filled(new StubEmbedder(), RetrieverOptions.defaults(), null);
		assertThatThrownBy(() -> r.add(new Passage("big", "f", "TOO LONG text"))).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("big").hasMessageContaining("900 tokens");
		assertThat(r.size()).isEqualTo(3);
	}

	@Test
	@DisplayName("options are validated")
	void options() {
		assertThat(RetrieverOptions.defaults()).isEqualTo(new RetrieverOptions(20, 5, 60, Mode.AUTO));
		assertThatThrownBy(() -> new RetrieverOptions(3, 5, 60, Mode.AUTO)).isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> new RetrieverOptions(20, 0, 60, Mode.AUTO)).isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> new RetrieverOptions(20, 5, -1, Mode.AUTO)).isInstanceOf(IllegalArgumentException.class);
	}
}
