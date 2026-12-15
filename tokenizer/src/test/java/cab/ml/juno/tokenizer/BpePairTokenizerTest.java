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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.node.GgufReader;

@DisplayName("BpePairTokenizer")
class BpePairTokenizerTest {

	@Test
	@DisplayName("gte-reranker-modernbert-base: [CLS] query [SEP] document [SEP] gives the reference ids on every fixture pair")
	void modernBertIdsMatchReference() throws Exception {
		Path file = WordPieceTokenizerParityLiveTest.modelsDir().resolve("gte-reranker-modernbert-base-Q8_0.gguf");
		assumeTrue(Files.exists(file), "model file not present: " + file);
		List<String[]> pairs = UnigramTokenizerParityLiveTest.rows("gte-reranker-modernbert-base.pairs.tsv");
		List<String[]> ids = UnigramTokenizerParityLiveTest.rows("gte-reranker-modernbert-base.ids.tsv");
		try (GgufReader r = GgufReader.open(file)) {
			GgufTokenizer bpe = GgufTokenizer.load(r);
			BpePairTokenizer tok = new BpePairTokenizer(bpe,
					(int) r.metaLong("tokenizer.ggml.seperator_token_id", bpe.eosTokenId()));
			for (int i = 0; i < pairs.size(); i++) {
				int[] want = Arrays.stream(ids.get(i)[1].split(",")).mapToInt(Integer::parseInt).toArray();
				assertThat(tok.encodePair(pairs.get(i)[1], pairs.get(i)[2])).as(pairs.get(i)[0]).containsExactly(want);
			}
		}
	}
}
