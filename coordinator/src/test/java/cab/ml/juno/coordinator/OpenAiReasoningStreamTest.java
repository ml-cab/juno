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
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.coordinator.GenerationLoopReasoningTest.ScriptedPipeline;
import cab.ml.juno.coordinator.GenerationLoopReasoningTest.ThinkingTokenizer;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.NodeDescriptor;
import cab.ml.juno.registry.NodeStatus;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.Sampler;

/**
 * Reasoning over HTTP: on {@code /v1/chat/completions} it arrives as {@code reasoning_content}, blocking and streamed,
 * for one choice and for several, and with a session; the answer's {@code content} never holds it. The native API
 * carries it as {@code reasoning} (blocking) and as events marked {@code "reasoning":true} (stream). The model is
 * scripted: its prompt ends inside {@code <think>}, its reply is "a b", {@code </think>}, "\n", "c".
 */
@DisplayName("Reasoning apart from the answer over HTTP")
class OpenAiReasoningStreamTest {

	private static final int PORT = 28197;
	private static final String BASE = "http://localhost:" + PORT;
	private static final long GB = 1024L * 1024 * 1024;
	private static final ObjectMapper JSON = new ObjectMapper();
	private static final HttpClient http = HttpClient.newHttpClient();
	private static InferenceApiServer server;

	@BeforeAll
	static void startServer() {
		List<NodeDescriptor> nodes = List.of(new NodeDescriptor("n1", "localhost", 9092, 4 * GB, 4 * GB,
				NodeStatus.READY, 1.0, Instant.now(), Instant.now()));
		var loop = new GenerationLoop(new ThinkingTokenizer(), Sampler.create(),
				new ScriptedPipeline(4, GenerationLoopReasoningTest.letter('a'), GenerationLoopReasoningTest.SPACE,
						GenerationLoopReasoningTest.letter('b'), GenerationLoopReasoningTest.CLOSE,
						GenerationLoopReasoningTest.NL, GenerationLoopReasoningTest.letter('c'),
						GenerationLoopReasoningTest.EOS),
				new KVCacheManager(new GpuKVCache(16L * 1024 * 1024), new CpuKVCache(64)));
		var scheduler = new RequestScheduler(16, loop, BatchConfig.of(4, 20));
		var registry = new ModelRegistry(ShardPlanner.create());
		// the model id selects the DeepSeek-R1 template, whose prompt ends inside <think>
		registry.register(ModelDescriptor.of("deepseek-r1-distill", "qwen2", 4, 2048,
				GenerationLoopReasoningTest.VOCAB, 32, QuantizationType.Q4_K_M, "/models/r1.gguf"), nodes);
		registry.markLoaded("deepseek-r1-distill");
		server = new InferenceApiServer(scheduler, registry, "BE");
		server.start(PORT);
	}

	@AfterAll
	static void stopServer() {
		if (server != null)
			server.stop();
	}

	private static String chat(String extra) {
		return """
				{"model":"deepseek-r1-distill","messages":[{"role":"user","content":"q"}],"max_tokens":12,
				 "temperature":0%s}
				""".formatted(extra);
	}

	private static HttpResponse<String> post(String path, String body) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(BASE + path)).header("Content-Type", "application/json")
				.POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
	}

	/** The JSON data lines of an SSE body, without the closing [DONE]. */
	private static List<JsonNode> events(String sse) throws Exception {
		List<JsonNode> out = new ArrayList<>();
		for (String line : sse.split("\n")) {
			String data = line.startsWith("data:") ? line.substring(5).strip() : null;
			if (data != null && !data.isEmpty() && !data.equals("[DONE]"))
				out.add(JSON.readTree(data));
		}
		return out;
	}

	/** The reasoning and the content one choice's deltas carry, concatenated. */
	private static String[] deltas(List<JsonNode> chunks, int index) {
		StringBuilder reasoning = new StringBuilder(), content = new StringBuilder();
		for (JsonNode c : chunks)
			for (JsonNode choice : c.get("choices"))
				if (choice.get("index").asInt() == index) {
					JsonNode d = choice.get("delta");
					if (d.has("reasoning_content"))
						reasoning.append(d.get("reasoning_content").asText());
					if (d.has("content") && !d.get("content").isNull())
						content.append(d.get("content").asText());
				}
		return new String[] { reasoning.toString(), content.toString() };
	}

	@Test
	@DisplayName("blocking: message.reasoning_content holds the reasoning, content only the answer")
	void blocking() throws Exception {
		JsonNode message = JSON.readTree(post("/v1/chat/completions", chat("")).body()).get("choices").get(0)
				.get("message");
		assertThat(message.get("reasoning_content").asText()).isEqualTo("a b");
		assertThat(message.get("content").asText()).isEqualTo("\nc");
	}

	@Test
	@DisplayName("streamed: reasoning_content deltas first, then content deltas; no content delta holds reasoning")
	void streamed() throws Exception {
		List<JsonNode> chunks = events(post("/v1/chat/completions", chat(",\"stream\":true")).body());
		String[] d = deltas(chunks, 0);
		assertThat(d[0]).isEqualTo("a b");
		assertThat(d[1]).isEqualTo("\nc");
		int lastReasoning = -1, firstContent = -1;
		for (int i = 0; i < chunks.size(); i++) {
			JsonNode delta = chunks.get(i).get("choices").get(0).get("delta");
			if (delta.has("reasoning_content"))
				lastReasoning = i;
			if (firstContent < 0 && delta.has("content") && !delta.get("content").asText().isEmpty())
				firstContent = i;
		}
		assertThat(lastReasoning).isLessThan(firstContent);
	}

	@Test
	@DisplayName("n = 2, blocking and streamed: each choice keeps its reasoning apart")
	void severalChoices() throws Exception {
		JsonNode choices = JSON.readTree(post("/v1/chat/completions", chat(",\"n\":2,\"seed\":1")).body())
				.get("choices");
		assertThat(choices).hasSize(2);
		for (JsonNode c : choices) {
			assertThat(c.get("message").get("reasoning_content").asText()).isEqualTo("a b");
			assertThat(c.get("message").get("content").asText()).isEqualTo("\nc");
		}
		List<JsonNode> chunks = events(post("/v1/chat/completions", chat(",\"n\":2,\"seed\":1,\"stream\":true")).body());
		for (int i = 0; i < 2; i++)
			assertThat(deltas(chunks, i)).containsExactly("a b", "\nc");
	}

	@Test
	@DisplayName("a session's turn keeps its reasoning apart")
	void session() throws Exception {
		JsonNode message = JSON.readTree(post("/v1/chat/completions", chat(",\"x_juno_session_id\":\"s-reason\""))
				.body()).get("choices").get(0).get("message");
		assertThat(message.get("reasoning_content").asText()).isEqualTo("a b");
		assertThat(message.get("content").asText()).isEqualTo("\nc");
	}

	@Test
	@DisplayName("tools on the DeepSeek-R1 template fail closed with 400 naming the template")
	void toolsFailClosed() throws Exception {
		HttpResponse<String> r = post("/v1/chat/completions",
				chat(",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]"));
		assertThat(r.statusCode()).isEqualTo(400);
		assertThat(r.body()).contains("deepseek-r1");
	}

	@Test
	@DisplayName("native API: reasoning beside text, and stream events marked reasoning")
	void nativeApi() throws Exception {
		String body = """
				{"modelId":"deepseek-r1-distill","messages":[{"role":"user","content":"q"}],
				 "sampling":{"temperature":0.0,"maxTokens":12}}
				""";
		JsonNode reply = JSON.readTree(post("/v1/inference", body).body());
		assertThat(reply.get("reasoning").asText()).isEqualTo("a b");
		assertThat(reply.get("text").asText()).isEqualTo("\nc");
		StringBuilder reasoning = new StringBuilder(), text = new StringBuilder();
		for (JsonNode e : events(post("/v1/inference/stream", body).body())) {
			if (e.get("isComplete").asBoolean())
				continue;
			(e.has("reasoning") && e.get("reasoning").asBoolean() ? reasoning : text).append(e.get("token").asText());
		}
		assertThat(reasoning.toString()).isEqualTo("a b");
		assertThat(text.toString()).isEqualTo("\nc");
	}
}
