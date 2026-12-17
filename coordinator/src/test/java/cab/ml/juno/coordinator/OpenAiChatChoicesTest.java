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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;

import cab.ml.juno.coordinator.SamplingFieldOptions.ChoicesStream;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.NodeDescriptor;
import cab.ml.juno.registry.NodeStatus;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * Several choices for one prompt over HTTP. The pipeline returns flat logits,
 * so every token is drawn by the request's random generator and the choices
 * differ only by their seeds.
 */
@DisplayName("n choices on /v1/chat/completions")
class OpenAiChatChoicesTest {

	private static final int PORT = 28194;
	private static final String BASE = "http://localhost:" + PORT + "/v1";
	private static final long GB = 1024L * 1024 * 1024;
	private static final int VOCAB = 64;
	private static final ObjectMapper JSON = new ObjectMapper();

	private static InferenceApiServer server;
	private static final HttpClient http = HttpClient.newHttpClient();

	/** Flat logits: the draw depends on the seed alone. */
	static final class FlatPipeline implements InferencePipeline {
		@Override
		public float[] forward(String requestId, int[] tokens, int startPos) {
			return new float[VOCAB];
		}

		@Override
		public int vocabSize() {
			return VOCAB;
		}
	}

	@BeforeAll
	static void startServer() {
		List<NodeDescriptor> nodes = List.of(new NodeDescriptor("n1", "localhost", 9092, 4 * GB, 4 * GB,
				NodeStatus.READY, 1.0, Instant.now(), Instant.now()));
		var kvCache = new KVCacheManager(new GpuKVCache(64L * 1024 * 1024), new CpuKVCache(256));
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), new FlatPipeline(), kvCache);
		var scheduler = new RequestScheduler(64, loop, BatchConfig.of(4, 20));
		var registry = new ModelRegistry(ShardPlanner.create());
		registry.register(ModelDescriptor.of("flat", "llama", 22, 2048, VOCAB, 32, QuantizationType.Q4_K_M,
				"/models/flat.gguf"), nodes);
		registry.markLoaded("flat");
		server = new InferenceApiServer(scheduler, registry, "BE");
		server.start(PORT);
	}

	@AfterAll
	static void stopServer() {
		if (server != null)
			server.stop();
	}

	@AfterEach
	void restoreOptions() {
		server.setSamplingFieldOptions(SamplingFieldOptions.defaults());
	}

	private static String body(String extra) {
		return """
				{"model":"flat","messages":[{"role":"user","content":"pick"}],"max_tokens":6,"temperature":1.0,
				 "top_p":1.0,"x_juno_top_k":0,"frequency_penalty":0%s}
				""".formatted(extra);
	}

	@Test
	@DisplayName("n = 3 returns three choices with indexes 0..2 and counts the prompt once")
	void threeChoices() throws Exception {
		JsonNode single = postJson(body(",\"seed\":5"));
		JsonNode three = postJson(body(",\"seed\":5,\"n\":3"));

		JsonNode choices = three.get("choices");
		assertThat(choices).hasSize(3);
		for (int i = 0; i < 3; i++)
			assertThat(choices.get(i).get("index").asInt()).isEqualTo(i);
		assertThat(three.get("usage").get("prompt_tokens").asInt())
				.isEqualTo(single.get("usage").get("prompt_tokens").asInt());
		int sum = 0;
		for (int i = 0; i < 3; i++)
			sum += postJson(body(",\"seed\":" + (5 + i))).get("usage").get("completion_tokens").asInt();
		assertThat(three.get("usage").get("completion_tokens").asInt()).isEqualTo(sum);
		assertThat(three.get("usage").get("total_tokens").asInt()).isEqualTo(
				three.get("usage").get("prompt_tokens").asInt() + three.get("usage").get("completion_tokens").asInt());
	}

	@Test
	@DisplayName("with a fixed seed s, choice i equals the single request with seed s + i")
	void choiceIEqualsSeedSPlusI() throws Exception {
		JsonNode three = postJson(body(",\"seed\":100,\"n\":3"));

		List<String> expected = new ArrayList<>();
		for (int i = 0; i < 3; i++)
			expected.add(postJson(body(",\"seed\":" + (100 + i))).get("choices").get(0).get("message").get("content")
					.asText());
		List<String> actual = new ArrayList<>();
		for (JsonNode c : three.get("choices"))
			actual.add(c.get("message").get("content").asText());

		assertThat(actual).containsExactlyElementsOf(expected);
		assertThat(expected).doesNotHaveDuplicates();
	}

	@Test
	@DisplayName("n = 1 and n absent give the same response apart from id, time and latency")
	void nOneEqualsAbsent() throws Exception {
		assertThat(stripVolatile(postJson(body(",\"seed\":9,\"n\":1"))))
				.isEqualTo(stripVolatile(postJson(body(",\"seed\":9"))));
	}

	@Test
	@DisplayName("n above --max-choices, and n with a session, are refused with param n")
	void outOfRangeIsRefused() throws Exception {
		var tooMany = post(body(",\"n\":17"));
		assertThat(tooMany.statusCode()).isEqualTo(400);
		assertThat(tooMany.body()).contains("\"param\":\"n\"");

		var session = post(body(",\"n\":2,\"x_juno_session_id\":\"s1\""));
		assertThat(session.statusCode()).isEqualTo(400);
		assertThat(session.body()).contains("x_juno_session_id");

		server.setSamplingFieldOptions(SamplingFieldOptions.of(300, 1, ChoicesStream.INTERLEAVED));
		assertThat(post(body(",\"n\":2")).statusCode()).isEqualTo(400);
	}

	@Test
	@DisplayName("interleaved streaming carries every index and ends with one [DONE]")
	void interleavedStream() throws Exception {
		List<Integer> indexes = streamIndexes(post(body(",\"seed\":3,\"n\":3,\"stream\":true")).body());

		assertThat(indexes).contains(0, 1, 2);
	}

	@Test
	@DisplayName("sequential streaming never goes back to a lower index, and matches the blocking text")
	void sequentialStream() throws Exception {
		server.setSamplingFieldOptions(SamplingFieldOptions.of(300, 16, ChoicesStream.SEQUENTIAL));
		String sse = post(body(",\"seed\":3,\"n\":3,\"stream\":true")).body();
		List<Integer> indexes = streamIndexes(sse);

		assertThat(indexes).contains(0, 1, 2).isSorted();
		JsonNode blocking = postJson(body(",\"seed\":3,\"n\":3"));
		for (int i = 0; i < 3; i++)
			assertThat(streamText(sse, i)).isEqualTo(blocking.get("choices").get(i).get("message").get("content")
					.asText());
	}

	private static List<Integer> streamIndexes(String sse) throws Exception {
		assertThat(sse.split("data: \\[DONE\\]", -1)).hasSize(2);
		assertThat(sse.strip()).endsWith("data: [DONE]");
		List<Integer> out = new ArrayList<>();
		for (String line : sse.split("\n")) {
			if (!line.startsWith("data: {"))
				continue;
			for (JsonNode c : JSON.readTree(line.substring(6)).get("choices"))
				out.add(c.get("index").asInt());
		}
		return out;
	}

	private static String streamText(String sse, int index) throws Exception {
		StringBuilder sb = new StringBuilder();
		for (String line : sse.split("\n")) {
			if (!line.startsWith("data: {"))
				continue;
			for (JsonNode c : JSON.readTree(line.substring(6)).get("choices")) {
				if (c.get("index").asInt() == index && c.get("delta").has("content"))
					sb.append(c.get("delta").get("content").asText());
			}
		}
		return sb.toString();
	}

	private static JsonNode stripVolatile(JsonNode root) {
		ObjectNode o = root.deepCopy();
		o.remove("id");
		o.remove("created");
		o.remove("x_juno_latency_ms");
		return o;
	}

	private static JsonNode postJson(String body) throws Exception {
		var response = post(body);
		assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
		return JSON.readTree(response.body());
	}

	private static HttpResponse<String> post(String body) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(BASE + "/chat/completions"))
				.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body)).build(),
				HttpResponse.BodyHandlers.ofString());
	}
}
