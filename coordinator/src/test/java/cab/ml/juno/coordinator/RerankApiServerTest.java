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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.node.PairScorer;
import cab.ml.juno.tokenizer.PairTokenizer;

/**
 * HTTP-level tests of the reranker server: a fake pair tokenizer (one token per word, {@code BOS q EOS EOS d EOS})
 * and a fake scorer whose score is minus the pair's length, so shorter documents rank first; context 8 tokens.
 */
@DisplayName("RerankApiServer")
class RerankApiServerTest {

	private static final int PORT = 28193;
	private static final String BASE = "http://localhost:" + PORT + "/v1";
	private static final HttpClient http = HttpClient.newHttpClient();
	private static final ObjectMapper JSON = new ObjectMapper();
	private static RerankApiServer server;

	static final class WordPairs implements PairTokenizer {
		static int[] words(String s) {
			String t = s.strip();
			return t.isEmpty() ? new int[0] : java.util.Arrays.stream(t.split("\\s+")).mapToInt(w -> 10 + w.length()).toArray();
		}

		@Override
		public int[] encodePair(String query, String document) {
			int[] q = words(query), d = words(document);
			int[] out = new int[q.length + d.length + 4];
			out[0] = 0;
			System.arraycopy(q, 0, out, 1, q.length);
			out[q.length + 1] = 2;
			out[q.length + 2] = 2;
			System.arraycopy(d, 0, out, q.length + 3, d.length);
			out[out.length - 1] = 2;
			return out;
		}

		@Override
		public int[] encode(String text) {
			return words(text);
		}

		@Override
		public String decode(int[] ids) {
			return "";
		}

		@Override
		public String decodeToken(int id) {
			return "";
		}

		@Override
		public int bosTokenId() {
			return 0;
		}

		@Override
		public int eosTokenId() {
			return 2;
		}

		@Override
		public int padTokenId() {
			return 1;
		}

		@Override
		public int vocabSize() {
			return 100;
		}

		@Override
		public String modelType() {
			return "fake";
		}

		@Override
		public boolean isReady() {
			return true;
		}
	}

	static final class LengthScorer implements PairScorer {
		@Override
		public int contextLength() {
			return 8;
		}

		@Override
		public float[] score(List<int[]> pairs) {
			float[] s = new float[pairs.size()];
			for (int i = 0; i < s.length; i++)
				s[i] = -pairs.get(i).length;
			return s;
		}
	}

	@BeforeAll
	static void start() {
		server = new RerankApiServer(new RerankHandler(new LengthScorer(), new WordPairs(), "tiny-reranker"));
		server.start(PORT);
	}

	@AfterAll
	static void stop() {
		if (server != null)
			server.stop();
	}

	@Test
	@DisplayName("results by score, highest first; top_n, documents on request, usage")
	void ordersAndCuts() throws Exception {
		JsonNode body = ok(post("/rerank",
				"{\"model\": \"tiny-reranker\", \"query\": \"q\", \"documents\": [\"a b c\", \"a\", {\"text\": \"a b\"}],"
						+ " \"top_n\": 2, \"return_documents\": true}"));
		JsonNode r = body.get("results");
		assertThat(r).hasSize(2);
		assertThat(r.get(0).get("index").asInt()).isEqualTo(1);
		assertThat(r.get(0).get("relevance_score").floatValue()).isEqualTo(-6f);
		assertThat(r.get(0).get("document").get("text").asText()).isEqualTo("a");
		assertThat(r.get(1).get("index").asInt()).isEqualTo(2);
		assertThat(body.get("model").asText()).isEqualTo("tiny-reranker");
		assertThat(body.get("usage").get("prompt_tokens").asInt()).isEqualTo(8 + 6 + 7);
	}

	@Test
	@DisplayName("without top_n every document comes back; equal scores keep request order; no documents unless asked")
	void allAndTies() throws Exception {
		JsonNode r = ok(post("/rerank", "{\"query\": \"q\", \"documents\": [\"x y\", \"a\", \"b c\", \"z\"], \"top_n\": 99}"))
				.get("results");
		assertThat(r).hasSize(4);
		assertThat(List.of(r.get(0).get("index").asInt(), r.get(1).get("index").asInt(), r.get(2).get("index").asInt(),
				r.get(3).get("index").asInt())).containsExactly(1, 3, 0, 2);
		assertThat(r.get(0).has("document")).isFalse();
	}

	@ParameterizedTest(name = "{0}")
	@CsvSource(delimiter = '|', value = { "missing query|{\"documents\": [\"a\"]}|query",
			"blank query|{\"query\": \"  \", \"documents\": [\"a\"]}|query",
			"no documents|{\"query\": \"q\", \"documents\": []}|documents",
			"blank document|{\"query\": \"q\", \"documents\": [\"a\", \" \"]}|documents",
			"document without text|{\"query\": \"q\", \"documents\": [{\"title\": \"a\"}]}|documents",
			"top_n zero|{\"query\": \"q\", \"documents\": [\"a\"], \"top_n\": 0}|top_n",
			"top_n fraction|{\"query\": \"q\", \"documents\": [\"a\"], \"top_n\": 1.5}|top_n",
			"dimensions|{\"query\": \"q\", \"documents\": [\"a\"], \"dimensions\": 4}|dimensions",
			"pooling|{\"query\": \"q\", \"documents\": [\"a\"], \"x_juno_pooling\": \"mean\"}|x_juno_pooling",
			"normalize|{\"query\": \"q\", \"documents\": [\"a\"], \"x_juno_normalize\": false}|x_juno_normalize",
			"return_documents text|{\"query\": \"q\", \"documents\": [\"a\"], \"return_documents\": \"yes\"}|return_documents" })
	@DisplayName("bad requests answer 400 naming the field")
	void refusals(String name, String body, String param) throws Exception {
		HttpResponse<String> r = post("/rerank", body);
		assertThat(r.statusCode()).as(r.body()).isEqualTo(400);
		assertThat(JSON.readTree(r.body()).get("error").get("param").asText()).isEqualTo(param);
	}

	@Test
	@DisplayName("a pair over the context is refused naming the document, its length and the limit")
	void overContext() throws Exception {
		HttpResponse<String> r = post("/rerank", "{\"query\": \"q\", \"documents\": [\"a\", \"a b c d\"]}");
		assertThat(r.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(r.body()).get("error");
		assertThat(err.get("code").asText()).isEqualTo("context_length_exceeded");
		assertThat(err.get("message").asText()).contains("document 1").contains("9 tokens").contains("8");
	}

	@Test
	@DisplayName("chat, embeddings and native inference answer 400 naming the model")
	void otherRoutesRefused() throws Exception {
		for (String path : new String[] { "/chat/completions", "/embeddings" }) {
			HttpResponse<String> r = post(path, "{\"input\": \"a\", \"messages\": []}");
			assertThat(r.statusCode()).as(path).isEqualTo(400);
			JsonNode err = JSON.readTree(r.body()).get("error");
			assertThat(err.get("code").asText()).isEqualTo("model_is_rerank_only");
			assertThat(err.get("message").asText()).contains("tiny-reranker").contains("/v1/rerank");
		}
		for (String path : new String[] { "/inference", "/inference/stream" }) {
			HttpResponse<String> r = post(path, "{\"modelId\": \"tiny-reranker\", \"prompt\": \"hi\"}");
			assertThat(r.statusCode()).as(path).isEqualTo(400);
			assertThat(JSON.readTree(r.body()).get("error").asText()).isEqualTo("MODEL_IS_RERANK_ONLY");
		}
	}

	@Test
	@DisplayName("the model list shows the model as a reranker")
	void modelsList() throws Exception {
		HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create(BASE + "/models")).GET().build(),
				HttpResponse.BodyHandlers.ofString());
		JsonNode m = JSON.readTree(r.body()).get("data").get(0);
		assertThat(m.get("id").asText()).isEqualTo("tiny-reranker");
		assertThat(m.get("x_juno_capability").asText()).isEqualTo("rerank");
		assertThat(m.get("x_juno_context_length").asInt()).isEqualTo(8);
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
