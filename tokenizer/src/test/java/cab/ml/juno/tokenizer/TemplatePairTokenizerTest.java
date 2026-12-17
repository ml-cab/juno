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
package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.node.GgufReader;

@DisplayName("TemplatePairTokenizer")
class TemplatePairTokenizerTest {

	static final String TEMPLATE = "<s>Q: {query}\nD: {document}</s>";

	@Test
	@DisplayName("fills both markers in one pass: a marker inside the query stays text")
	void fillsOnce() {
		TemplatePairTokenizer t = new TemplatePairTokenizer(new SimpleTokenizer(), TEMPLATE);
		assertThat(t.fill("a", "b")).isEqualTo("<s>Q: a\nD: b</s>");
		assertThat(t.fill("x {document} y", "doc")).isEqualTo("<s>Q: x {document} y\nD: doc</s>");
		assertThat(t.fill("q", "{query}")).isEqualTo("<s>Q: q\nD: {query}</s>");
	}

	@Test
	@DisplayName("a template without both markers is refused")
	void refusesIncompleteTemplate() {
		assertThatThrownBy(() -> new TemplatePairTokenizer(new SimpleTokenizer(), "Q: {query}"))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("{document}");
	}

	@Test
	@DisplayName("Qwen3-Reranker: the file's template gives the reference ids on every fixture pair")
	void qwen3IdsMatchReference() throws Exception {
		Path file = WordPieceTokenizerParityLiveTest.modelsDir().resolve("qwen3-reranker-0.6b-q8_0.gguf");
		assumeTrue(Files.exists(file), "model file not present: " + file);
		List<String[]> pairs = UnigramTokenizerParityLiveTest.rows("qwen3-reranker-0.6b.pairs.tsv");
		List<String[]> ids = UnigramTokenizerParityLiveTest.rows("qwen3-reranker-0.6b.ids.tsv");
		try (GgufReader r = GgufReader.open(file)) {
			TemplatePairTokenizer tok = new TemplatePairTokenizer(GgufTokenizer.load(r),
					r.metaString("tokenizer.chat_template.rerank"));
			for (int i = 0; i < pairs.size(); i++) {
				int[] want = Arrays.stream(ids.get(i)[1].split(",")).mapToInt(Integer::parseInt).toArray();
				assertThat(tok.encodePair(pairs.get(i)[1], pairs.get(i)[2])).as(pairs.get(i)[0]).containsExactly(want);
			}
		}
	}
}
