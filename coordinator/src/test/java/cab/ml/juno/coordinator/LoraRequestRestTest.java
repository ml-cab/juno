package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Instant;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.node.CyclicForwardPassHandler;
import cab.ml.juno.node.ForwardPassHandler;
import cab.ml.juno.node.LocalInferencePipeline;
import cab.ml.juno.node.LoraRequestSelections;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.NodeDescriptor;
import cab.ml.juno.registry.NodeStatus;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardMap;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/** x_juno_loras (OpenAI) and loras (native) over HTTP: refusals name the field and the adapters; a served name runs. */
@DisplayName("Per-request adapters over REST")
class LoraRequestRestTest {

	static final int PORT = 28093;
	static final String BASE = "http://localhost:" + PORT + "/v1";
	static final HttpClient HTTP = HttpClient.newHttpClient();
	static final ObjectMapper JSON = new ObjectMapper();
	static InferenceApiServer server;

	@BeforeAll
	static void start() {
		long gb = 1024L * 1024 * 1024;
		List<NodeDescriptor> nodes = List.of(new NodeDescriptor("n1", "localhost", 9092, 8 * gb, 8 * gb,
				NodeStatus.READY, 1.0, Instant.now(), Instant.now()));
		ShardMap map = ShardPlanner.create().plan("tinyllama", 22, 186L * 1024 * 1024, nodes);
		List<ForwardPassHandler> handlers = List.of(new CyclicForwardPassHandler(42));
		var pipeline = LocalInferencePipeline.from(map, handlers, 32_000, 2_048, 32);
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), pipeline,
				new KVCacheManager(new GpuKVCache(128L * 1024 * 1024), new CpuKVCache(256)));
		var registry = new ModelRegistry(ShardPlanner.create());
		registry.register(ModelDescriptor.of("tinyllama", "llama", 22, 2_048, 32_000, 32, QuantizationType.Q4_K_M,
				"/models/tinyllama.gguf"), nodes);
		registry.markLoaded("tinyllama");
		server = new InferenceApiServer(new RequestScheduler(64, loop), registry, "BE");
		server.start(PORT);
	}

	@AfterAll
	static void stop() {
		server.stop();
	}

	@AfterEach
	void unserve() {
		LoraRequestSelections.shared().serve(List.of());
	}

	static HttpResponse<String> post(String path, String body) throws Exception {
		return HTTP.send(HttpRequest.newBuilder(URI.create(BASE + path)).header("Content-Type", "application/json")
				.POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
	}

	static String chat(String loras) {
		return "{\"model\":\"tinyllama\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
				+ "\"x_juno_loras\":" + loras + "}";
	}

	static String nativeBody(String loras) {
		return "{\"modelId\":\"tinyllama\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
				+ "\"sampling\":{\"maxTokens\":2},\"loras\":" + loras + "}";
	}

	@Test
	@DisplayName("OpenAI: without --lora-serve 400 naming it; unknown adapter 400 naming it; bad shape 400; served runs")
	void openAi() throws Exception {
		HttpResponse<String> none = post("/chat/completions", chat("[{\"name\":\"billing\"}]"));
		assertThat(none.statusCode()).isEqualTo(400);
		JsonNode err = JSON.readTree(none.body()).path("error");
		assertThat(err.path("param").asText()).isEqualTo("x_juno_loras");
		assertThat(err.path("message").asText()).contains("--lora-serve");

		LoraRequestSelections.shared().serve(List.of("billing"));
		HttpResponse<String> unknown = post("/chat/completions", chat("[{\"name\":\"cooking\"}]"));
		assertThat(unknown.statusCode()).isEqualTo(400);
		assertThat(unknown.body()).contains("cooking").contains("billing");
		assertThat(post("/chat/completions", chat("[\"billing\"]")).statusCode()).isEqualTo(400);
		assertThat(post("/chat/completions", chat("[{\"name\":\"billing\",\"scale\":0.5}]")).statusCode())
				.isEqualTo(200);
		assertThat(post("/chat/completions", chat("[]")).statusCode()).isEqualTo(200);
	}

	@Test
	@DisplayName("native: loras takes the same objects; unknown adapter 400 BAD_REQUEST; served runs")
	void nativeApi() throws Exception {
		LoraRequestSelections.shared().serve(List.of("billing"));
		HttpResponse<String> unknown = post("/inference", nativeBody("[{\"name\":\"cooking\"}]"));
		assertThat(unknown.statusCode()).isEqualTo(400);
		assertThat(JSON.readTree(unknown.body()).path("error").asText()).isEqualTo("BAD_REQUEST");
		assertThat(unknown.body()).contains("cooking");
		assertThat(post("/inference", nativeBody("[{\"name\":\"billing\"}]")).statusCode()).isEqualTo(200);
		assertThat(post("/inference", nativeBody("null")).statusCode()).isEqualTo(200);
	}
}
