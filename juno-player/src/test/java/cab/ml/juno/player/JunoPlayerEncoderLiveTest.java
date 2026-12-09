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
 * {@link JunoPlayer} on a dedicated embedding model (all-MiniLM-L6-v2 Q8_0 from the model directory, skipped
 * when absent): {@code embed(String)} works, every generation method refuses naming the model, and the
 * embedding API server answers {@code /v1/embeddings} and refuses chat.
 */
@DisplayName("JunoPlayer on an embedding model")
class JunoPlayerEncoderLiveTest {

	static final String FILE = "all-MiniLM-L6-v2-Q8_0.gguf";
	static final int PORT = 28192;
	static JunoPlayer player;

	static Path model() {
		String p = System.getProperty("juno.models.dir");
		if (p == null || p.isBlank())
			p = System.getenv("JUNO_MODELS_DIR");
		Path dir = p == null || p.isBlank() ? Path.of(System.getProperty("user.home"), ".cache", "juno", "models") : Path.of(p);
		return dir.resolve(FILE);
	}

	@BeforeAll
	static void load() throws Exception {
		assumeTrue(Files.exists(model()), "model file not present: " + model());
		player = JunoPlayer.builder(model()).build();
	}

	@AfterAll
	static void close() {
		if (player != null)
			player.close();
	}

	@Test
	@DisplayName("embed(String): 384 values at unit length; related texts closer than unrelated ones")
	void embedText() {
		assertThat(player.isEmbeddingModel()).isTrue();
		assertThat(player.modelId()).isEqualTo("all-minilm-l6-v2"); // the store entry's id, matched by file name
		float[] q = player.embed("What is the capital of France?");
		float[] a = player.embed("Paris is the capital and most populous city of France.");
		float[] b = player.embed("The quick brown fox jumps over the lazy dog.");
		assertThat(q).hasSize(384);
		double n = 0;
		for (float f : q)
			n += f * f;
		assertThat(Math.sqrt(n)).isCloseTo(1.0, org.assertj.core.api.Assertions.within(1e-5));
		assertThat(dot(q, a)).isGreaterThan(dot(q, b) + 0.2);
	}

	@Test
	@DisplayName("chat(), streamPublisher(), scheduler() and startApiServer() refuse, naming the model")
	void generationRefused() {
		List<ChatMessage> m = List.of(ChatMessage.user("hi"));
		for (Runnable call : List.<Runnable>of(() -> player.chat(m), () -> player.streamPublisher(m), player::scheduler,
				() -> player.startApiServer(PORT + 1)))
			assertThatThrownBy(call::run).isInstanceOf(UnsupportedOperationException.class)
					.hasMessageContaining(player.modelId()).hasMessageContaining("embedding model");
	}

	@Test
	@DisplayName("a text over the 512-token context is refused naming the limit")
	void overContextRefused() {
		assertThatThrownBy(() -> player.embed("word ".repeat(600))).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("512");
	}

	@Test
	@DisplayName("the embedding API server: /v1/embeddings answers, chat completions answers 400")
	void apiServer() throws Exception {
		var server = player.startEmbeddingApiServer(PORT);
		try {
			HttpClient http = HttpClient.newHttpClient();
			ObjectMapper json = new ObjectMapper();
			HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create("http://localhost:" + PORT + "/v1/embeddings"))
					.POST(HttpRequest.BodyPublishers.ofString("{\"input\": [\"Hello, world!\", \"second\"]}")).build(),
					HttpResponse.BodyHandlers.ofString());
			assertThat(r.statusCode()).as(r.body()).isEqualTo(200);
			JsonNode body = json.readTree(r.body());
			assertThat(body.get("data")).hasSize(2);
			assertThat(body.get("data").get(0).get("embedding")).hasSize(384);
			assertThat(body.get("usage").get("prompt_tokens").asInt()).isEqualTo(6 + 3);
			HttpResponse<String> chat = http.send(
					HttpRequest.newBuilder(URI.create("http://localhost:" + PORT + "/v1/chat/completions"))
							.POST(HttpRequest.BodyPublishers.ofString("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"))
							.build(),
					HttpResponse.BodyHandlers.ofString());
			assertThat(chat.statusCode()).isEqualTo(400);
			assertThat(chat.body()).contains("model_is_embedding_only");
		} finally {
			server.stop();
		}
	}

	@Test
	@DisplayName("the console's answer line: token count, dimensions, the first eight values")
	void consoleLine() throws Exception {
		EncoderModel m = EncoderModel.load(model(), "all-minilm-l6-v2", List.of());
		assertThat(EncoderConsole.describe(m, "Hello, world!")).startsWith("tokens 6  dimensions 384  [")
				.endsWith(", ...]");
		assertThat(EncoderConsole.startupLine(m, 8080)).contains("all-minilm-l6-v2").contains("bert")
				.contains("384 dimensions").contains("context 512").contains("pooling mean").contains("CPU")
				.contains("/v1/embeddings");
	}

	private static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += a[i] * b[i];
		return s;
	}
}
