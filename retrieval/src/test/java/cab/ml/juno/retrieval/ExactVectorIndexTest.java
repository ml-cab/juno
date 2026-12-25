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
import java.util.Comparator;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("ExactVectorIndex: exact top-k by dot product")
class ExactVectorIndexTest {

	private static float[] unit(Random r, int dims) {
		float[] v = new float[dims];
		double n = 0;
		for (int i = 0; i < dims; i++) {
			v[i] = (float) r.nextGaussian();
			n += v[i] * v[i];
		}
		for (int i = 0; i < dims; i++)
			v[i] /= (float) Math.sqrt(n);
		return v;
	}

	private static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += a[i] * b[i];
		return s;
	}

	@Test
	@DisplayName("top-k equals a full sort of every dot product")
	void exact() {
		Random r = new Random(7);
		ExactVectorIndex index = new ExactVectorIndex("m");
		List<float[]> vs = new ArrayList<>();
		for (int i = 0; i < 500; i++) {
			float[] v = unit(r, 32);
			vs.add(v);
			index.add(new Passage("p" + i, "f", ""), v);
		}
		float[] q = unit(r, 32);
		List<String> expected = new ArrayList<>();
		List<Integer> order = new ArrayList<>();
		for (int i = 0; i < 500; i++)
			order.add(i);
		order.sort(Comparator.comparingDouble((Integer i) -> dot(vs.get(i), q)).reversed());
		for (int i = 0; i < 10; i++)
			expected.add("p" + order.get(i));
		assertThat(index.search("m", q, 10)).extracting(h -> h.passage().id()).containsExactlyElementsOf(expected);
	}

	@Test
	@DisplayName("equal scores come back in insertion order")
	void ties() {
		ExactVectorIndex index = new ExactVectorIndex("m");
		for (String id : List.of("a", "b", "c"))
			index.add(new Passage(id, "f", ""), new float[] { 1, 0 });
		assertThat(index.search("m", new float[] { 1, 0 }, 3)).extracting(h -> h.passage().id()).containsExactly("a", "b",
				"c");
	}

	@Test
	@DisplayName("a query of another model or another dimension is refused, naming the models")
	void mismatches() {
		ExactVectorIndex index = new ExactVectorIndex("model-a");
		index.add(new Passage("a", "f", ""), new float[] { 1, 0 });
		assertThatThrownBy(() -> index.search("model-b", new float[] { 1, 0 }, 1)).hasMessageContaining("model-a")
				.hasMessageContaining("model-b");
		assertThatThrownBy(() -> index.search("model-a", new float[] { 1, 0, 0 }, 1))
				.isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> index.add(new Passage("b", "f", ""), new float[] { 1 }))
				.isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	@DisplayName("delete frees the row, never returns it, and keeps the insertion order of the rest")
	void delete() {
		ExactVectorIndex index = new ExactVectorIndex("m");
		for (String id : List.of("a", "b", "c", "d"))
			index.add(new Passage(id, "f", ""), new float[] { 1, 0 });
		assertThat(index.delete("b")).isTrue();
		assertThat(index.delete("b")).isFalse();
		assertThat(index.size()).isEqualTo(3);
		assertThat(index.search("m", new float[] { 1, 0 }, 5)).extracting(h -> h.passage().id()).containsExactly("a", "c",
				"d");
		index.add(new Passage("b", "f", ""), new float[] { 1, 0 });
		assertThat(index.search("m", new float[] { 1, 0 }, 5)).extracting(h -> h.passage().id()).containsExactly("a", "c",
				"d", "b");
	}

	@Test
	@DisplayName("k must be positive; an empty index returns nothing")
	void edges() {
		ExactVectorIndex index = new ExactVectorIndex("m");
		assertThat(index.search("m", new float[] { 1 }, 3)).isEmpty();
		assertThatThrownBy(() -> index.search("m", new float[] { 1 }, 0)).isInstanceOf(IllegalArgumentException.class);
	}
}
