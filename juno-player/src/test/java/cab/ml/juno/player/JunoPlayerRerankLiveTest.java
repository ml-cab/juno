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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.tokenizer.ChatMessage;

/**
 * {@link JunoPlayer} on a reranker (bge-reranker-base Q8_0 from the model directory, skipped when absent):
 * {@code rerank} ranks the answer first under its store id, generation and embeddings refuse naming the model, the
 * console line lists the ranking, and the rerank server answers {@code /v1/rerank} and refuses the rest.
 */
@DisplayName("JunoPlayer on a reranker")
class JunoPlayerRerankLiveTest {

	static final String FILE = "bge-reranker-base-Q8_0.gguf";
	static final int PORT = 28194;
	static final String QUERY = "what is panda?";
	static final List<String> DOCS = List.of("hi",
			"The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species "
					+ "endemic to China.");
	static JunoPlayer player;

	@BeforeAll
	static void load() throws Exception {
		Path dir = JunoPlayerEncoderLiveTest.model().getParent();
		Path file = dir.resolve(FILE);
		assumeTrue(Files.exists(file), "model file not present: " + file);
		player = JunoPlayer.builder(file).build();
	}

	@AfterAll
	static void close() {
		if (player != null)
			player.close();
	}

	@Test
	@DisplayName("rerank puts the answer first, under the store id, with the reference scores")
	void ranks() {
		assertThat(player.isReranker()).isTrue();
		assertThat(player.isEmbeddingModel()).isFalse();
		assertThat(player.modelId()).isEqualTo("bge-reranker-base");
		List<RerankModel.Ranked> r = player.rerank(QUERY, DOCS);
		assertThat(r).extracting(RerankModel.Ranked::index).containsExactly(1, 0);
		// float64 oracle on these pairs (fixtures p02, p01): 6.2264, -8.1516
		assertThat(r.get(0).score()).isCloseTo(6.2264f, org.assertj.core.data.Offset.offset(0.01f));
		assertThat(r.get(1).score()).isCloseTo(-8.1516f, org.assertj.core.data.Offset.offset(0.01f));
	}

	@Test
	@DisplayName("generation, embeddings and the other servers refuse naming the model; bad input is refused")
	void refusals() {
		assertThatThrownBy(() -> player.chat(List.of(ChatMessage.user("hi"))))
				.isInstanceOf(UnsupportedOperationException.class).hasMessageContaining("bge-reranker-base")
				.hasMessageContaining("rerank(");
		assertThatThrownBy(() -> player.embed("hi")).isInstanceOf(UnsupportedOperationException.class)
				.hasMessageContaining("no embeddings");
		assertThatThrownBy(() -> player.startEmbeddingApiServer(PORT)).isInstanceOf(UnsupportedOperationException.class)
				.hasMessageContaining("startRerankApiServer");
		assertThatThrownBy(() -> player.startApiServer(PORT)).isInstanceOf(UnsupportedOperationException.class);
		assertThatThrownBy(() -> player.rerank(" ", DOCS)).isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> player.rerank(QUERY, List.of("a", ""))).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("document 1");
		assertThatThrownBy(() -> player.rerank(QUERY, List.of("word ".repeat(600))))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("512");
	}

	@Test
	@DisplayName("the console line ranks the documents")
	void consoleLine() {
		String out = RerankConsole.describe(player.rerankModel(), QUERY + " || hi || " + DOCS.get(1));
		assertThat(out).contains("1. [1]").contains("2. [0]");
		assertThatThrownBy(() -> RerankConsole.describe(player.rerankModel(), QUERY))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("||");
	}

	@Test
	@DisplayName("the rerank server answers /v1/rerank and refuses embeddings")
	void server() throws Exception {
		var server = player.startRerankApiServer(PORT);
		try {
			HttpClient http = HttpClient.newHttpClient();
			ObjectMapper json = new ObjectMapper();
			String body = json.writeValueAsString(java.util.Map.of("query", QUERY, "documents", DOCS, "top_n", 1));
			HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create("http://localhost:" + PORT + "/v1/rerank"))
					.POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
			assertThat(r.statusCode()).as(r.body()).isEqualTo(200);
			JsonNode results = json.readTree(r.body()).get("results");
			assertThat(results).hasSize(1);
			assertThat(results.get(0).get("index").asInt()).isEqualTo(1);
			HttpResponse<String> e = http.send(
					HttpRequest.newBuilder(URI.create("http://localhost:" + PORT + "/v1/embeddings"))
							.POST(HttpRequest.BodyPublishers.ofString("{\"input\": \"hi\"}")).build(),
					HttpResponse.BodyHandlers.ofString());
			assertThat(e.statusCode()).isEqualTo(400);
			assertThat(e.body()).contains("model_is_rerank_only");
		} finally {
			server.stop();
		}
	}
}
