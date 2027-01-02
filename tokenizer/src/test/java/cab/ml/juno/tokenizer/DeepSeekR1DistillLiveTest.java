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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.node.GgufReader;

/**
 * A DeepSeek-R1-Distill-Qwen GGUF end to end through the tokenizer module: its declared pre-tokenizer, its special
 * pieces, and the chat template the resolver gives it. The expected ids come from the published {@code tokenizer.json}
 * of DeepSeek-R1-Distill-Qwen-7B (the test kit's {@code PublishedTokenizer}), never from Juno; the 1.5B and 7B files
 * share that tokenizer. The plain-text corpus is held by {@link TokenIdParityLiveTest} (vocabulary
 * {@code r1-distill-qwen}).
 *
 * <p>The file is looked up in the model directory ({@link WordPieceTokenizerParityLiveTest#modelsDir()}); a missing
 * file skips the test.
 */
@DisplayName("DeepSeek-R1-Distill-Qwen: pre-tokenizer, special pieces and chat template on the real file")
class DeepSeekR1DistillLiveTest {

	private static final String BOS = DeepSeekR1ChatTemplate.BOS;
	private static final String EOS = DeepSeekR1ChatTemplate.EOS;
	private static final String USER = DeepSeekR1ChatTemplate.USER;
	private static final String ASSISTANT = DeepSeekR1ChatTemplate.ASSISTANT;

	private static Path file() {
		Path dir = WordPieceTokenizerParityLiveTest.modelsDir();
		Path found = Stream.of("DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf")
				.map(dir::resolve).filter(Files::exists).findFirst().orElse(null);
		assumeTrue(found != null, "no DeepSeek-R1-Distill-Qwen file in " + dir);
		return found;
	}

	@Test
	@DisplayName("the declared pre-tokenizer is implemented and named in the load line")
	void preTokenizerIsNamed() throws Exception {
		try (GgufReader r = GgufReader.open(file())) {
			assertThat(r.metaString("tokenizer.ggml.pre")).isEqualTo("deepseek-r1-qwen");
			assertThat(GgufTokenizer.describe(r)).contains("pre-split=deepseek-r1-qwen");
		}
	}

	@Test
	@DisplayName("a rendered prompt, a reply with reasoning and a second turn encode to the published ids")
	void chatStringsMatchThePublishedTokenizer() throws Exception {
		try (GgufReader r = GgufReader.open(file())) {
			GgufTokenizer tok = GgufTokenizer.load(r);
			assertThat(tok.bosTokenId()).isEqualTo(151646);
			assertThat(tok.eosTokenId()).isEqualTo(151643);
			assertThat(tok.encode(BOS + "You are helpful." + USER + "What is 2+2?" + ASSISTANT + "<think>\n"))
					.containsExactly(151646, 2610, 525, 10950, 13, 151644, 3838, 374, 220, 17, 10, 17, 30, 151645, 151648, 198);
			// the file asks for a BOS; the published ids below carry none
			assertThat(tok.encode("<think>\nOkay.\n</think>\n\nThe answer is 4." + EOS))
					.containsExactly(151646, 151648, 198, 32313, 624, 151649, 271, 785, 4226, 374, 220, 19, 13, 151643);
			assertThat(tok.encode(USER + "Hi" + ASSISTANT + "Hello!" + EOS + USER + "Again" + ASSISTANT + "<think>\n"))
					.containsExactly(151646, 151644, 13048, 151645, 9707, 0, 151643, 151644, 30385, 151645, 151648, 198);
			// the reasoning tags decode to nothing, as Qwen3's do: they are told apart by id, not by text
			assertThat(tok.decodeToken(151648)).isEmpty();
			assertThat(tok.decodeToken(151649)).isEmpty();
			assertThat(tok.reasoningTagIds()).as("<think> and </think> are one piece each").containsExactly(151648, 151649);
		}
	}

	@Test
	@DisplayName("the file's template is a published revision, and the resolver renders it as that revision of deepseek-r1")
	void templateResolvesToTheNamedOne() throws Exception {
		try (GgufReader r = GgufReader.open(file())) {
			String published;
			try (InputStream in = getClass().getResourceAsStream("/chat-templates/deepseek-r1-distill.jinja")) {
				published = new String(in.readAllBytes(), StandardCharsets.UTF_8);
			}
			String own = r.metaString(GgufChatTemplateResolver.METADATA_KEY);
			String earlier = published.replace(ASSISTANT + "<think>\\n'", ASSISTANT + "'");
			assertThat(own).as("the current revision or the earlier one, nothing else").isIn(published, earlier);
			// the caller's file-name guess is ChatML: the declared pre-tokenizer overrides it
			ChatTemplate t = GgufChatTemplateResolver.resolve(r, "chatml");
			assertThat(t.modelType()).isEqualTo("deepseek-r1");
			String prompt = BOS + "You are helpful." + USER + "What is 2+2?" + ASSISTANT + (own.equals(published) ? "<think>\n" : "");
			assertThat(t.format(List.of(ChatMessage.system("You are helpful."), ChatMessage.user("What is 2+2?"))))
					.isEqualTo(prompt);
		}
	}
}
