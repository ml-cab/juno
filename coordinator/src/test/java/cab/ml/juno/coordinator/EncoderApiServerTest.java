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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.node.EncoderConfig;
import cab.ml.juno.node.PoolingMode;
import cab.ml.juno.node.TextEncoder;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * HTTP-level tests of the encoder-only server: a fake 4-wide encoder whose state at position {@code i} is
 * {@code [i+1, 2, 3, 4]}, context 6, mean pooling from its config, truncation sizes 4 and 2.
 */
@DisplayName("EncoderApiServer")
class EncoderApiServerTest {

	private static final int PORT = 28191;
	private static final String BASE = "http://localhost:" + PORT + "/v1";
	private static final HttpClient http = HttpClient.newHttpClient();
	private static final ObjectMapper JSON = new ObjectMapper();
	private static EncoderApiServer server;

	static final class FakeEncoder implements TextEncoder {
		private final EncoderConfig cfg = new EncoderConfig("bert", 1, 4, 2, 8, 1e-12f, 6, PoolingMode.MEAN, 2, 0f, 1f, null);

		@Override
		public EncoderConfig config() {
			return cfg;
		}

		@Override
		public float[][] encode(int[] ids) {
			float[][] x = new float[ids.length][];
			for (int i = 0; i < ids.length; i++)
				x[i] = new float[] { i + 1, 2, 3, 4 };
			return x;
		}
	}

	@BeforeAll
	static void start() {
		server = new EncoderApiServer(new EncoderEmbeddingsHandler(new FakeEncoder(), new SimpleTokenizer(), "tiny-encoder",
				List.of(4, 2)));
		server.start(PORT);
	}

	@AfterAll
	static void stop() {
		if (server != null)
			server.stop();
	}

	@Test
	@DisplayName("default: the file's pooling, unit length")
	void defaultUnitLength() throws Exception {
		// mean over positions 1,2,3 -> [2, 2, 3, 4], norm sqrt(33)
		JsonNode body = ok(post("/embeddings", "{\"input\": \"a b c\"}"));
		JsonNode e = body.get("data").get(0).get("embedding");
		assertThat(e).hasSize(4);
		assertThat(e.get(0).doubleValue()).isCloseTo(2 / Math.sqrt(33), within(1e-6));
		assertThat(e.get(3).doubleValue()).isCloseTo(4 / Math.sqrt(33), within(1e-6));
		assertThat(body.get("model").asText()).isEqualTo("tiny-encoder");
		assertThat(body.get("usage").get("prompt_tokens").asInt()).isEqualTo(3);
	}

	@Test
	@DisplayName("x_juno_normalize false returns the raw pooled vector")
	void rawOptOut() throws Exception {
		JsonNode e = ok(post("/embeddings", "{\"input\": \"a b c\", \"x_juno_normalize\": false}")).get("data").get(0)
				.get("embedding");
		assertThat(e.get(0).floatValue()).isEqualTo(2f);
		assertThat(e.get(1).floatValue()).isEqualTo(2f);
	}

	@Test
	@DisplayName("x_juno_pooling overrides the file's pooling")
	void poolingOverride() throws Exception {
		JsonNode e = ok(post("/embeddings", "{\"input\": \"a b c\", \"x_juno_pooling\": \"cls\", \"x_juno_normalize\": false}"))
				.get("data").get(0).get("embedding");
		assertThat(e.get(0).floatValue()).isEqualTo(1f);
	}

	@Test
	@DisplayName("dimensions from the model's list: truncated, unit length")
	void dimensionsAccepted() throws Exception {
		JsonNode e = ok(post("/embeddings", "{\"input\": \"a b c\", \"dimensions\": 2}")).get("data").get(0)
				.get("embedding");
		assertThat(e).hasSize(2);
		assertThat(Math.hypot(e.get(0).doubleValue(), e.get(1).doubleValue())).isCloseTo(1.0, within(1e-6));
	}

	@Test
	@DisplayName("dimensions outside the model's list is refused naming the field and the sizes")
	void dimensionsRefused() throws Exception {
		HttpResponse<String> r = post("/embeddings", "{\"input\": \"a\", \"dimensions\": 3}");
		assertThat(r.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(r.body()).get("error");
		assertThat(err.get("param").asText()).isEqualTo("dimensions");
		assertThat(err.get("message").asText()).contains("4").contains("2");
	}

	@Test
	@DisplayName("dimensions with x_juno_normalize false is refused, not silently re-normalized")
	void dimensionsWithRawRefused() throws Exception {
		HttpResponse<String> r = post("/embeddings", "{\"input\": \"a\", \"dimensions\": 2, \"x_juno_normalize\": false}");
		assertThat(r.statusCode()).isEqualTo(400);
		assertThat(JSON.readTree(r.body()).get("error").get("param").asText()).isEqualTo("dimensions");
	}

	@Test
	@DisplayName("an input over the context is refused naming the limit, never truncated")
	void overContextRefused() throws Exception {
		HttpResponse<String> r = post("/embeddings", "{\"input\": [\"a\", \"a b c d e f g\"]}");
		assertThat(r.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(r.body()).get("error");
		assertThat(err.get("code").asText()).isEqualTo("context_length_exceeded");
		assertThat(err.get("message").asText()).contains("7").contains("6");
	}

	@Test
	@DisplayName("chat and native inference routes answer 400 naming the model")
	void generationRoutesRefused() throws Exception {
		HttpResponse<String> chat = post("/chat/completions", "{\"messages\": [{\"role\":\"user\",\"content\":\"hi\"}]}");
		assertThat(chat.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(chat.body()).get("error");
		assertThat(err.get("code").asText()).isEqualTo("model_is_embedding_only");
		assertThat(err.get("message").asText()).contains("tiny-encoder").contains("/v1/embeddings");
		for (String path : new String[] { "/inference", "/inference/stream" }) {
			HttpResponse<String> r = post(path, "{\"modelId\": \"tiny-encoder\", \"prompt\": \"hi\"}");
			assertThat(r.statusCode()).as(path).isEqualTo(400);
			JsonNode body = JSON.readTree(r.body());
			assertThat(body.get("error").asText()).isEqualTo("MODEL_IS_EMBEDDING_ONLY");
			assertThat(body.get("message").asText()).contains("tiny-encoder");
		}
	}

	@Test
	@DisplayName("POST /v1/rerank answers 400: an embedding model is not a reranker")
	void rerankRefused() throws Exception {
		HttpResponse<String> r = post("/rerank", "{\"query\": \"q\", \"documents\": [\"a\"]}");
		assertThat(r.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(r.body()).get("error");
		assertThat(err.get("code").asText()).isEqualTo("model_is_not_reranker");
		assertThat(err.get("message").asText()).contains("tiny-encoder");
	}

	@Test
	@DisplayName("the model list shows the model with its capability")
	void modelsList() throws Exception {
		HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create(BASE + "/models")).GET().build(),
				HttpResponse.BodyHandlers.ofString());
		JsonNode m = JSON.readTree(r.body()).get("data").get(0);
		assertThat(m.get("id").asText()).isEqualTo("tiny-encoder");
		assertThat(m.get("x_juno_capability").asText()).isEqualTo("embedding");
		assertThat(m.get("x_juno_dimensions").asInt()).isEqualTo(4);
		assertThat(m.get("created").asLong()).isPositive();
	}

	private static JsonNode ok(HttpResponse<String> r) throws Exception {
		assertThat(r.statusCode()).as(r.body()).isEqualTo(200);
		return JSON.readTree(r.body());
	}

	private static HttpResponse<String> post(String path, String body) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(BASE + path)).header("Content-Type", "application/json")
				.POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
	}
}
