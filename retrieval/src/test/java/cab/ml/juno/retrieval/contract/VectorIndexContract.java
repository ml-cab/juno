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
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.VectorIndex;

/**
 * The contract every {@link VectorIndex} keeps. An implementation's test extends this class and supplies a fresh,
 * empty index for the model id {@link #MODEL}; the tests are the same for every backend.
 */
public abstract class VectorIndexContract {

	protected static final String MODEL = "contract-model";

	protected abstract VectorIndex newIndex(String modelId);

	private static List<String> ids(List<Hit> hits) {
		return hits.stream().map(h -> h.passage().id()).toList();
	}

	private static float[] v(float x, float y) {
		double n = Math.sqrt(x * x + y * y);
		return new float[] { (float) (x / n), (float) (y / n) };
	}

	private VectorIndex filled() {
		VectorIndex index = newIndex(MODEL);
		index.add(new Passage("east", "f", ""), v(1, 0));
		index.add(new Passage("north-east", "f", ""), v(1, 1));
		index.add(new Passage("north", "f", ""), v(0, 1));
		index.add(new Passage("west", "f", ""), v(-1, 0));
		return index;
	}

	@Test
	void nearestFirstAtMostK() {
		assertThat(ids(filled().search(MODEL, v(1, 0.2f), 2))).containsExactly("east", "north-east");
	}

	@Test
	void equalScoresInInsertionOrder() {
		VectorIndex index = newIndex(MODEL);
		for (String id : List.of("a", "b", "c"))
			index.add(new Passage(id, "f", ""), v(1, 0));
		assertThat(ids(index.search(MODEL, v(1, 0), 3))).containsExactly("a", "b", "c");
	}

	@Test
	void emptyIndexAndBadK() {
		assertThat(newIndex(MODEL).search(MODEL, v(1, 0), 3)).isEmpty();
		assertThatThrownBy(() -> filled().search(MODEL, v(1, 0), 0)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void otherModelAndDimensionRefused() {
		VectorIndex index = filled();
		assertThat(index.modelId()).isEqualTo(MODEL);
		assertThatThrownBy(() -> index.search("other-model", v(1, 0), 1)).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("other-model");
		assertThatThrownBy(() -> index.search(MODEL, new float[] { 1, 0, 0 }, 1))
				.isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> index.add(new Passage("z", "f", ""), new float[] { 1 }))
				.isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void liveIdRefused() {
		VectorIndex index = filled();
		assertThatThrownBy(() -> index.add(new Passage("east", "f", ""), v(1, 0)))
				.isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void deletedNeverReturned() {
		VectorIndex index = filled();
		assertThat(index.delete("east")).isTrue();
		assertThat(index.delete("east")).isFalse();
		assertThat(index.size()).isEqualTo(3);
		assertThat(ids(index.search(MODEL, v(1, 0), 4))).doesNotContain("east");
	}

	@Test
	void deleteThenAddIsAnUpdate() {
		VectorIndex index = filled();
		index.delete("west");
		index.add(new Passage("west", "f", ""), v(1, 0.1f));
		assertThat(ids(index.search(MODEL, v(1, 0.1f), 1))).containsExactly("west");
	}
}
