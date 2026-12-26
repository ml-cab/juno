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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("PlayerEmbedder: the model's prefixes go in front of queries and documents; raw adds none")
class PlayerEmbedderTest {

	@Test
	void prefixes() {
		assertThat(PlayerEmbedder.prefixed("search_query: ", "where is it")).isEqualTo("search_query: where is it");
		assertThat(PlayerEmbedder.prefixed(null, "plain")).isEqualTo("plain");
		assertThat(PlayerEmbedder.prefixed("", "plain")).isEqualTo("plain");
	}
}
