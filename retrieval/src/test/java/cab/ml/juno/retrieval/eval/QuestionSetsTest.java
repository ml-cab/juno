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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Passage;

@DisplayName("QuestionSets: question, accepted sources, marker per line")
class QuestionSetsTest {

	private static List<Question> read(String text) {
		return QuestionSets.readTsv(new ByteArrayInputStream(text.getBytes(StandardCharsets.UTF_8)), "set.tsv");
	}

	@Test
	void format() {
		List<Question> qs = read("Where is it?\ta.md|b.md\tthe marker\n\nWhat now?\tc.md\tnow\n");
		assertThat(qs).hasSize(2);
		assertThat(qs.get(0).sources()).containsExactly("a.md", "b.md");
		assertThat(qs.get(0).answers(new Passage("b.md#x", "b.md", "holds the marker here"))).isTrue();
		assertThat(qs.get(0).answers(new Passage("c.md#x", "c.md", "holds the marker here"))).isFalse();
		assertThat(qs.get(0).answers(new Passage("a.md#x", "a.md", "no match"))).isFalse();
	}

	@Test
	void malformedLineNamed() {
		assertThatThrownBy(() -> read("ok\ta.md\tm\nbroken line\n")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("set.tsv").hasMessageContaining("line 2");
	}
}
