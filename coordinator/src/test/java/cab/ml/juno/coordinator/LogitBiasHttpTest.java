package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Instant;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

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
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * logit_bias over HTTP: the token ids are checked against the loaded model's
 * vocabulary, and a refusal is a 400 that names the field on both surfaces.
 */
@DisplayName("logit_bias over HTTP")
class LogitBiasHttpTest {

	private static final int PORT = 28193;
	private static final String BASE = "http://localhost:" + PORT + "/v1";
	private static final long GB = 1024L * 1024 * 1024;
	private static final int VOCAB = StubInferencePipeline.VOCAB_SIZE;

	private static InferenceApiServer server;
	private static final HttpClient http = HttpClient.newHttpClient();

	@BeforeAll
	static void startServer() {
		List<NodeDescriptor> nodes = List.of(new NodeDescriptor("n1", "localhost", 9092, 4 * GB, 4 * GB,
				NodeStatus.READY, 1.0, Instant.now(), Instant.now()));
		var kvCache = new KVCacheManager(new GpuKVCache(64L * 1024 * 1024), new CpuKVCache(256));
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), new StubInferencePipeline(), kvCache);
		var scheduler = new RequestScheduler(16, loop);
		var registry = new ModelRegistry(ShardPlanner.create());
		registry.register(ModelDescriptor.of("stub", "llama", 22, 2048, VOCAB, 32, QuantizationType.Q4_K_M,
				"/models/stub.gguf"), nodes);
		registry.markLoaded("stub");
		server = new InferenceApiServer(scheduler, registry, "BE");
		server.start(PORT);
	}

	@AfterAll
	static void stopServer() {
		if (server != null)
			server.stop();
	}

	private static String chat(String bias) {
		return """
				{"model":"stub","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0,
				 "logit_bias":%s}
				""".formatted(bias);
	}

	private static String nativeBody(String bias) {
		return """
				{"modelId":"stub","messages":[{"role":"user","content":"hi"}],
				 "sampling":{"maxTokens":3,"temperature":0,"logitBias":%s}}
				""".formatted(bias);
	}

	@Test
	@DisplayName("chat completions: an id at the vocabulary size is a 400 with param logit_bias")
	void chatRefusesAnIdOutsideTheVocabulary() throws Exception {
		var response = post("/chat/completions", chat("{\"" + VOCAB + "\": 5}"));

		assertThat(response.statusCode()).isEqualTo(400);
		assertThat(response.body()).contains("\"param\":\"logit_bias\"").contains("vocabulary");
	}

	@Test
	@DisplayName("chat completions: a valid bias is accepted")
	void chatAcceptsAValidBias() throws Exception {
		var response = post("/chat/completions", chat("{\"" + (VOCAB - 1) + "\": -100, \"3\": 2.5}"));

		assertThat(response.statusCode()).isEqualTo(200);
	}

	@Test
	@DisplayName("chat completions streaming: refused before any chunk is written")
	void chatStreamingRefusesBeforeStreaming() throws Exception {
		var response = post("/chat/completions", chat("{\"1\": 500}").replace("\"max_tokens\"", "\"stream\":true,\"max_tokens\""));

		assertThat(response.statusCode()).isEqualTo(400);
		assertThat(response.body()).contains("logit_bias");
	}

	@Test
	@DisplayName("native inference: an id outside the vocabulary is a 400 naming logitBias")
	void nativeRefusesAnIdOutsideTheVocabulary() throws Exception {
		var response = post("/inference", nativeBody("{\"" + VOCAB + "\": 1}"));

		assertThat(response.statusCode()).isEqualTo(400);
		assertThat(response.body()).contains("logitBias");
	}

	@Test
	@DisplayName("native inference: a valid bias is accepted")
	void nativeAcceptsAValidBias() throws Exception {
		var response = post("/inference", nativeBody("{\"7\": -100}"));

		assertThat(response.statusCode()).isEqualTo(200);
	}

	private static HttpResponse<String> post(String path, String body) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(BASE + path)).header("Content-Type", "application/json")
				.POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
	}
}
