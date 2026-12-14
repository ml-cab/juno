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
package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.tokenizer.ChatMessage;

/**
 * {@link JunoPlayer} on a decoder reranker (Qwen3-Reranker 0.6B Q8_0 from the model directory, skipped when absent):
 * the file is recognized as a reranker, not a chat model; {@code rerank} ranks the answer first under the store id;
 * generation and embeddings refuse naming the model; the console line names the decoder.
 */
@DisplayName("JunoPlayer on a decoder reranker")
class JunoPlayerDecoderRerankLiveTest {

	@Test
	void ranksAndRefuses() throws Exception {
		Path file = JunoPlayerEncoderLiveTest.model().getParent().resolve("qwen3-reranker-0.6b-q8_0.gguf");
		assumeTrue(Files.exists(file), "model file not present: " + file);
		try (JunoPlayer player = JunoPlayer.builder(file).build()) {
			assertThat(player.isReranker()).isTrue();
			assertThat(player.modelId()).isEqualTo("qwen3-reranker-0.6b");
			List<RerankModel.Ranked> r = player.rerank("How many people live in Berlin?",
					List.of("New York City is famous for the Metropolitan Museum of Art.",
							"Berlin has a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers."));
			assertThat(r).extracting(RerankModel.Ranked::index).containsExactly(1, 0);
			assertThat(r.get(0).score()).isPositive(); // log-odds of "yes"
			assertThat(r.get(1).score()).isNegative();
			assertThatThrownBy(() -> player.chat(List.of(ChatMessage.user("hi"))))
					.isInstanceOf(UnsupportedOperationException.class).hasMessageContaining("qwen3-reranker-0.6b");
			assertThatThrownBy(() -> player.embed("hi")).isInstanceOf(UnsupportedOperationException.class);
			assertThat(RerankConsole.startupLine(player.rerankModel(), 0)).contains("Reranker qwen3-reranker-0.6b (qwen3)");
		}
	}
}
