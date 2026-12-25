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

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Bm25Index: keyword search")
class Bm25IndexTest {

	private static Bm25Index of(String... texts) {
		Bm25Index index = new Bm25Index();
		for (int i = 0; i < texts.length; i++)
			index.add(new Passage("p" + i, "f", texts[i]));
		return index;
	}

	private static List<String> ids(List<Hit> hits) {
		return hits.stream().map(h -> h.passage().id()).toList();
	}

	@Test
	@DisplayName("an identifier query finds the one passage holding it")
	void identifier() {
		Bm25Index index = of("The server answers with error 4021 sometimes.", "ERR_4021 means the adapter is missing.",
				"Errors are logged.");
		assertThat(ids(index.search("what is ERR_4021", 3))).first().isEqualTo("p1");
	}

	@Test
	@DisplayName("a rare term outranks a common one")
	void rareTerm() {
		Bm25Index index = of("cache cache", "cache", "cache session", "cache");
		assertThat(ids(index.search("cache session", 1))).containsExactly("p2");
	}

	@Test
	@DisplayName("a shorter passage with the same term count ranks first (length normalization)")
	void lengthNormalization() {
		Bm25Index index = of("rerank " + "filler ".repeat(40), "rerank filler", "other words");
		assertThat(ids(index.search("rerank", 2))).containsExactly("p1", "p0");
	}

	@Test
	@DisplayName("an empty index and a query with no known term return nothing; k must be positive")
	void emptyAndBadK() {
		assertThat(new Bm25Index().search("anything", 5)).isEmpty();
		assertThat(of("alpha").search("beta", 5)).isEmpty();
		assertThatThrownBy(() -> of("alpha").search("alpha", 0)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	@DisplayName("a deleted passage never comes back; size counts live passages; an unknown id is a no-op")
	void delete() {
		Bm25Index index = of("alpha beta", "alpha gamma", "delta");
		assertThat(index.delete("p0")).isTrue();
		assertThat(index.delete("p0")).isFalse();
		assertThat(index.delete("nope")).isFalse();
		assertThat(index.size()).isEqualTo(2);
		assertThat(ids(index.search("alpha beta", 5))).containsExactly("p1");
	}

	@Test
	@DisplayName("after compact the scores equal a fresh index of the live passages")
	void compact() {
		Bm25Index churned = of("alpha beta", "alpha gamma gamma", "delta alpha", "beta beta");
		churned.delete("p0");
		churned.delete("p3");
		churned.compact();
		Bm25Index fresh = new Bm25Index();
		fresh.add(new Passage("p1", "f", "alpha gamma gamma"));
		fresh.add(new Passage("p2", "f", "delta alpha"));
		assertThat(churned.search("alpha gamma", 5)).isEqualTo(fresh.search("alpha gamma", 5));
	}

	@Test
	@DisplayName("adding an id twice is refused")
	void duplicate() {
		Bm25Index index = of("alpha");
		assertThatThrownBy(() -> index.add(new Passage("p0", "f", "beta"))).isInstanceOf(IllegalArgumentException.class);
	}
}
