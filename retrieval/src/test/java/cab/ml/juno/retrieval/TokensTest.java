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

@DisplayName("Tokens: words, camelCase parts, and identifiers kept whole")
class TokensTest {

	@Test
	@DisplayName("an identifier with _ gives its parts and itself, lowercased")
	void underscore() {
		assertThat(Tokens.of("ERR_4021")).containsExactly("err", "4021", "err_4021");
	}

	@Test
	@DisplayName("a flag keeps its name whole without the leading dashes")
	void flag() {
		assertThat(Tokens.of("--max-bias-entries")).containsExactly("max", "bias", "entries", "max-bias-entries");
	}

	@Test
	@DisplayName("camelCase gives the whole word and its parts")
	void camelCase() {
		assertThat(Tokens.of("JunoPlayer")).containsExactly("junoplayer", "juno", "player");
	}

	@Test
	@DisplayName("a path and an error code keep their whole form; a sentence end does not glue to the word")
	void pathAndCode() {
		assertThat(Tokens.of("POST /v1/rerank.")).containsExactly("post", "v1", "rerank", "v1/rerank");
		assertThat(Tokens.of("ORA-00942")).containsExactly("ora", "00942", "ora-00942");
	}

	@Test
	@DisplayName("plain prose gives words only")
	void prose() {
		assertThat(Tokens.of("Keep the chat fast, across turns!")).containsExactly("keep", "the", "chat", "fast", "across",
				"turns");
	}
}
