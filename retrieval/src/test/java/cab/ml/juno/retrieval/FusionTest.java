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

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Fusion: reciprocal rank fusion")
class FusionTest {

	private static Hit h(String id) {
		return new Hit(new Passage(id, "f", id), 0);
	}

	@Test
	@DisplayName("worked example: A,B,C and C,A,D fuse to A,C,B,D at k = 60")
	void workedExample() {
		List<Hit> fused = Fusion.rrf(60, List.of(List.of(h("A"), h("B"), h("C")), List.of(h("C"), h("A"), h("D"))), 10);
		assertThat(fused).extracting(x -> x.passage().id()).containsExactly("A", "C", "B", "D");
		assertThat(fused.get(0).score()).isEqualTo(1.0 / 61 + 1.0 / 62);
	}

	@Test
	@DisplayName("equal fused scores keep the order of the first ranking; keep cuts the list")
	void tiesAndKeep() {
		List<Hit> fused = Fusion.rrf(60, List.of(List.of(h("A"), h("B")), List.of(h("B"), h("A"))), 1);
		assertThat(fused).extracting(x -> x.passage().id()).containsExactly("A");
	}

	@Test
	@DisplayName("one ranking passes through in order")
	void single() {
		assertThat(Fusion.rrf(60, List.of(List.of(h("X"), h("Y"))), 5)).extracting(x -> x.passage().id())
				.containsExactly("X", "Y");
	}
}
