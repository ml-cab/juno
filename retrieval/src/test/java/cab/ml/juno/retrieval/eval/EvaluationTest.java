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
package cab.ml.juno.retrieval.eval;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Embedder;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Mode;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.Reranker;

@DisplayName("Evaluation: ranks and metrics through a real Retriever")
class EvaluationTest {

	/** Direction by topic word: cache east, gpu north, else west. */
	static final Embedder STUB = new Embedder() {
		private float[] of(String t) {
			return t.contains("cache") ? new float[] { 1, 0 } : t.contains("gpu") ? new float[] { 0, 1 } : new float[] { -1, 0 };
		}

		@Override
		public String modelId() {
			return "stub";
		}

		@Override
		public float[] embedQuery(String text) {
			return of(text);
		}

		@Override
		public float[] embedDocument(String text) {
			return of(text);
		}

		@Override
		public float[] embedRaw(String text) {
			return of(text);
		}
	};

	static final List<Passage> CORPUS = List.of(new Passage("kv", "kv.md", "the cache keeps keys"),
			new Passage("dev", "dev.md", "gpu layers on the device"),
			new Passage("flag", "flags.md", "--max-choices limits answers"));

	@Test
	@DisplayName("vector ranks: cache question first, gpu question first, flag question third; MRR (1 + 1 + 1/3) / 3")
	void ranksAndMetrics() {
		List<Question> qs = List.of(new Question("where does the cache live", List.of("kv.md"), "cache"),
				new Question("what runs on the gpu", List.of("dev.md"), "gpu"),
				new Question("which setting limits answers on the gpu", List.of("flags.md"), "max-choices"));
		Report r = Evaluation.builder(STUB, CORPUS).set("prose", qs).arm(Mode.VECTOR, false).build().run();
		Report.Result v = r.result("prose", "VECTOR");
		assertThat(v.ranks()).containsExactly(1, 1, 3);
		assertThat(v.top1()).isEqualTo(2);
		assertThat(v.top5()).isEqualTo(3);
		assertThat(v.mrr()).isCloseTo((1 + 1 + 1.0 / 3) / 3, org.assertj.core.data.Offset.offset(1e-12));
	}

	@Test
	@DisplayName("only the arms asked are scored; a reranked arm is labelled +R")
	void arms() {
		Reranker reverse = (q, hits) -> {
			List<Hit> out = new ArrayList<>(hits);
			Collections.reverse(out);
			return out;
		};
		List<Question> qs = List.of(new Question("what does --max-choices do", List.of("flags.md"), "max-choices"));
		Report r = Evaluation.builder(STUB, CORPUS).reranker(reverse).set("ids", qs).arm(Mode.KEYWORD, false)
				.arm(Mode.AUTO, true).build().run();
		assertThat(r.arms()).containsExactly("KEYWORD", "AUTO+R");
		assertThat(r.result("ids", "KEYWORD").ranks()).containsExactly(1);
	}

	@Test
	@DisplayName("fitting while indexing: a refused passage is split, and every indexed part is embedded once")
	void fitsWhileIndexing() {
		java.util.concurrent.atomic.AtomicInteger embedded = new java.util.concurrent.atomic.AtomicInteger();
		Embedder fourWords = new Embedder() {
			@Override
			public String modelId() {
				return "stub";
			}

			@Override
			public float[] embedQuery(String text) {
				return STUB.embedQuery(text);
			}

			@Override
			public float[] embedDocument(String text) {
				if (text.split("\\s+").length > 4)
					throw new IllegalArgumentException("too long");
				embedded.incrementAndGet();
				return STUB.embedDocument(text);
			}

			@Override
			public float[] embedRaw(String text) {
				return STUB.embedRaw(text);
			}
		};
		List<Passage> corpus = List.of(new Passage("long", "kv.md", "the cache keeps keys and values between turns"),
				new Passage("short", "dev.md", "gpu layers"));
		List<Question> qs = List.of(new Question("where does the cache live", List.of("kv.md"), "cache"));
		Report r = Evaluation.builder(fourWords, corpus).fitWhileIndexing(true).set("s", qs).arm(Mode.VECTOR, false)
				.build().run();
		assertThat(r.corpusSize()).isEqualTo(3); // long -> long~1, long~2; short
		assertThat(embedded.get()).isEqualTo(3);
		assertThat(r.result("s", "VECTOR").ranks()).containsExactly(1);
		assertThat(r.notes()).containsKey("fitted while indexing");
	}

	@Test
	@DisplayName("validate lists the questions no passage answers")
	void validate() {
		Question none = new Question("nothing answers this", List.of("nowhere.md"), "x");
		Evaluation e = Evaluation.builder(STUB, CORPUS).set("s", List.of(none)).arm(Mode.VECTOR, false).build();
		assertThat(e.validate()).containsExactly(none);
		assertThat(Map.of("s", 1)).isNotEmpty();
	}
}
