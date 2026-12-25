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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Vectors: dot product, unit length, the same-model check")
class VectorsTest {

	@Test
	void dot() {
		assertThat(Vectors.dot(new float[] { 1, 2, 3 }, new float[] { 4, 5, 6 })).isEqualTo(32.0);
	}

	@Test
	void unit() {
		float[] u = Vectors.unit(new float[] { 3, 4 });
		assertThat(u[0]).isEqualTo(0.6f);
		assertThat(u[1]).isEqualTo(0.8f);
		assertThat(Vectors.unit(new float[] { 0, 0 })).containsExactly(0, 0);
	}

	@Test
	void sameModel() {
		Vectors.requireSameModel("m", "m");
		assertThatThrownBy(() -> Vectors.requireSameModel("model-a", "model-b")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("model-a").hasMessageContaining("model-b");
	}
}
