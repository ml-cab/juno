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
package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** {@link EmbeddingVectors}: unit length, and the truncation recipe for {@code dimensions}. */
@DisplayName("EmbeddingVectors")
class EmbeddingVectorsTest {

	@Test
	@DisplayName("normalize scales to unit length and keeps direction")
	void normalize() {
		float[] v = EmbeddingVectors.normalize(new float[] { 3f, 4f });
		assertThat(v[0]).isCloseTo(0.6f, within(1e-7f));
		assertThat(v[1]).isCloseTo(0.8f, within(1e-7f));
	}

	@Test
	@DisplayName("a zero vector stays zero instead of becoming NaN")
	void normalizeZero() {
		assertThat(EmbeddingVectors.normalize(new float[] { 0f, 0f, 0f })).containsExactly(0f, 0f, 0f);
	}

	@Test
	@DisplayName("truncate: layer-norm the full vector, keep the first dims, then unit length")
	void truncate() {
		// [1, 2, 3, 4]: mean 2.5, variance 1.25 -> layer norm [-1.3416, -0.4472, 0.4472, 1.3416] (eps 1e-5);
		// first two [-1.3416, -0.4472] -> unit length [-0.9487, -0.3162].
		float[] v = EmbeddingVectors.truncate(new float[] { 1f, 2f, 3f, 4f }, 2);
		assertThat(v).hasSize(2);
		assertThat(v[0]).isCloseTo(-0.948683f, within(1e-5f));
		assertThat(v[1]).isCloseTo(-0.316228f, within(1e-5f));
	}

	@Test
	@DisplayName("truncate to the full width is the layer-normed vector at unit length")
	void truncateFullWidth() {
		float[] v = EmbeddingVectors.truncate(new float[] { 1f, 2f, 3f, 4f }, 4);
		double n = 0;
		for (float f : v)
			n += f * f;
		assertThat(Math.sqrt(n)).isCloseTo(1.0, within(1e-6));
		assertThat(v[0]).isCloseTo(-0.670820f, within(1e-5f));
	}
}
