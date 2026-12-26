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

import java.util.List;
import java.util.function.Consumer;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Passage;

@DisplayName("Fitting: a refused passage is halved until every part fits")
class FittingTest {

	/** Refuses texts of more than four words, as a model refuses an input over its length. */
	private static final Consumer<String> FOUR_WORDS = text -> {
		if (text.split("\\s+").length > 4)
			throw new IllegalArgumentException("too long");
	};

	@Test
	void halves() {
		Fitting.Result r = Fitting.fit(List.of(new Passage("p", "f", "one two three four five six seven eight nine"),
				new Passage("q", "f", "short text")), FOUR_WORDS);
		assertThat(r.passages()).extracting(Passage::id).containsExactly("p~1", "p~2~1", "p~2~2", "q");
		assertThat(r.passages()).allMatch(p -> p.text().split("\\s+").length <= 4);
		assertThat(r.before()).isEqualTo(2);
		assertThat(r.after()).isEqualTo(4);
		assertThat(r.passages().get(0).source()).isEqualTo("f");
	}
}
