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

package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * The DeepSeek-R1 chat format: the named template, held to the strings the embedded template of the R1-Distill files
 * defines ({@code chat-templates/deepseek-r1-distill.jinja}, the {@code chat_template} of the published
 * {@code tokenizer_config.json}, copied verbatim). That template uses {@code set} and {@code namespace}, which
 * {@link MiniJinjaTemplate} refuses, so the named template is what renders these files.
 */
@DisplayName("DeepSeek-R1 chat template: the named template renders the published format")
class DeepSeekR1ChatTemplateTest {

	private static final String BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>";
	private static final String EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>";
	private static final String USER = "<\uff5cUser\uff5c>";
	private static final String ASSISTANT = "<\uff5cAssistant\uff5c>";

	static Stream<Arguments> conversations() {
		return Stream.of(
				Arguments.of("system and one user turn",
						List.of(ChatMessage.system("You are helpful."), ChatMessage.user("What is 2+2?")),
						BOS + "You are helpful." + USER + "What is 2+2?" + ASSISTANT + "<think>\n"),
				Arguments.of("one user turn, no system", List.of(ChatMessage.user("Hi")),
						BOS + USER + "Hi" + ASSISTANT + "<think>\n"),
				Arguments.of("an earlier reply keeps only what follows its last </think>",
						List.of(ChatMessage.user("Hi"), ChatMessage.assistant("<think>\nhmm\n</think>\n\nHello!"),
								ChatMessage.user("Again")),
						BOS + USER + "Hi" + ASSISTANT + "\n\nHello!" + EOS + USER + "Again" + ASSISTANT + "<think>\n"),
				Arguments.of("an earlier reply without reasoning is kept whole",
						List.of(ChatMessage.user("Hi"), ChatMessage.assistant("Hello!"), ChatMessage.user("Again")),
						BOS + USER + "Hi" + ASSISTANT + "Hello!" + EOS + USER + "Again" + ASSISTANT + "<think>\n"),
				Arguments.of("the system prompt goes first wherever it stands; the last one wins",
						List.of(ChatMessage.system("A"), ChatMessage.user("Hi"), ChatMessage.system("B")),
						BOS + "B" + USER + "Hi" + ASSISTANT + "<think>\n"));
	}

	@ParameterizedTest(name = "{0}")
	@MethodSource("conversations")
	@DisplayName("the named template renders the published format")
	void namedTemplate(String name, List<ChatMessage> messages, String expected) {
		assertThat(ChatTemplate.forModelType("deepseek-r1").format(messages)).isEqualTo(expected);
	}

	@Test
	@DisplayName("the embedded template is refused at parse (it uses set and namespace), so the named one is used")
	void embeddedTemplateIsRefusedAtParse() throws IOException {
		String published = published();
		assertThatThrownBy(() -> new MiniJinjaTemplate(published)).isInstanceOf(MiniJinjaException.class);
	}

	@Test
	@DisplayName("the earlier revision ends the prompt at the assistant piece, without <think>")
	void earlierRevision() {
		DeepSeekR1ChatTemplate earlier = new DeepSeekR1ChatTemplate(false);
		assertThat(earlier.opensReasoning()).isFalse();
		assertThat(earlier.format(List.of(ChatMessage.user("Hi"), ChatMessage.assistant("<think>\nhmm\n</think>\n\nHello!"),
				ChatMessage.user("Again")))).isEqualTo(BOS + USER + "Hi" + ASSISTANT + "\n\nHello!" + EOS + USER + "Again" + ASSISTANT);
	}

	@Test
	@DisplayName("the revision follows the embedded source: the published one opens reasoning, the earlier one does not")
	void revisionFollowsTheSource() throws IOException {
		String current = published();
		assertThat(DeepSeekR1ChatTemplate.forSource(current).opensReasoning()).isTrue();
		String earlier = current.replace(ASSISTANT + "<think>\\n'", ASSISTANT + "'");
		assertThat(earlier).isNotEqualTo(current);
		assertThat(DeepSeekR1ChatTemplate.forSource(earlier).opensReasoning()).isFalse();
		assertThat(((DeepSeekR1ChatTemplate) ChatTemplate.forModelType("deepseek-r1")).opensReasoning())
				.as("the named template is the current revision").isTrue();
	}

	@Test
	@DisplayName("the family key is deepseek-r1")
	void modelType() {
		assertThat(ChatTemplate.forModelType("deepseek-r1").modelType()).isEqualTo("deepseek-r1");
	}

	private static String published() throws IOException {
		try (InputStream in = DeepSeekR1ChatTemplateTest.class.getResourceAsStream("/chat-templates/deepseek-r1-distill.jinja")) {
			assertThat(in).isNotNull();
			return new String(in.readAllBytes(), StandardCharsets.UTF_8);
		}
	}
}
