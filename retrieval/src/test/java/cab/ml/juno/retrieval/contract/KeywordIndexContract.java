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
package cab.ml.juno.retrieval.contract;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.KeywordIndex;
import cab.ml.juno.retrieval.Passage;

/**
 * The contract every {@link KeywordIndex} keeps. An implementation's test extends this class and supplies a fresh,
 * empty index; the tests are the same for every backend.
 */
public abstract class KeywordIndexContract {

	protected abstract KeywordIndex newIndex();

	private KeywordIndex of(String... texts) {
		KeywordIndex index = newIndex();
		for (int i = 0; i < texts.length; i++)
			index.add(new Passage("p" + i, "f", texts[i]));
		return index;
	}

	private static List<String> ids(List<Hit> hits) {
		return hits.stream().map(h -> h.passage().id()).toList();
	}

	@Test
	void atMostKInDescendingOrder() {
		List<Hit> hits = of("alpha", "alpha alpha", "alpha beta", "gamma").search("alpha", 2);
		assertThat(hits).hasSizeLessThanOrEqualTo(2);
		assertThat(hits).extracting(Hit::score).isSortedAccordingTo((a, b) -> Double.compare(b, a));
	}

	@Test
	void equalScoresInInsertionOrder() {
		assertThat(ids(of("same words", "same words", "same words").search("words", 3))).containsExactly("p0", "p1",
				"p2");
	}

	@Test
	void emptyIndexAndBadK() {
		assertThat(newIndex().search("anything", 3)).isEmpty();
		assertThatThrownBy(() -> of("alpha").search("alpha", 0)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void liveIdRefused() {
		KeywordIndex index = of("alpha");
		assertThatThrownBy(() -> index.add(new Passage("p0", "f", "beta"))).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void deletedNeverReturned() {
		KeywordIndex index = of("alpha one", "alpha two");
		assertThat(index.delete("p0")).isTrue();
		assertThat(index.delete("p0")).isFalse();
		assertThat(index.size()).isEqualTo(1);
		assertThat(ids(index.search("alpha one", 5))).doesNotContain("p0");
	}

	@Test
	void deleteThenAddIsAnUpdate() {
		KeywordIndex index = of("old text here");
		index.delete("p0");
		index.add(new Passage("p0", "f", "new words"));
		assertThat(ids(index.search("old", 5))).isEmpty();
		assertThat(ids(index.search("new", 5))).containsExactly("p0");
	}
}
