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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.DisplayName;

@DisplayName("QueryShape: does a query hold an identifier?")
class QueryShapeTest {

	@ParameterizedTest
	@ValueSource(strings = { "What does ERR_4021 mean?", "Which default has --max-choices?", "What does /v1/rerank return?",
			"Is x_juno_session_id refused with n?", "How do I build a JunoPlayer?", "Why ORA-00942?", "Is Q4_K_M supported?",
			"What does JUNO_MAX_CHOICES set?" })
	void identifiers(String query) {
		assertThat(QueryShape.hasIdentifier(query)).as(query).isTrue();
	}

	@ParameterizedTest
	@ValueSource(strings = { "How do I keep a chat fast across turns?", "Can a model run on two machines?",
			"Why is the first answer slower than the second?", "What happens when the GPU runs out of memory?",
			"Can I use it from Java?" })
	void prose(String query) {
		assertThat(QueryShape.hasIdentifier(query)).as(query).isFalse();
	}
}
