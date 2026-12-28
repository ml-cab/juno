package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Instant;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.kvcache.ServeScheduleOptions;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.NodeDescriptor;
import cab.ml.juno.registry.NodeStatus;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * Every streamed chat reply opens with the chunk that carries the assistant role and the AI disclosure, also when the
 * whole prompt is already in the KV cache and when several clients stream at once.
 */
class StreamOpeningChunkTest {

	private static final int PORT = 28198;
	private static final long GB = 1024L * 1024 * 1024;
	/** Longer than {@link SharedPrefixPool#MIN_SHARED_TOKENS}, so a repeat finds all of it in the KV cache. */
	private static final String PROMPT = "Name three colours that go well together and say in one short sentence for"
			+ " each of them why a painter would pick it for the wall of a small and rather dark room";

	private final HttpClient http = HttpClient.newHttpClient();
	private RequestScheduler scheduler;
	private InferenceApiServer server;

	@AfterEach
	void tearDown() {
		http.close();
		if (server != null)
			server.stop();
		if (scheduler != null)
			scheduler.shutdown();
	}

	@ParameterizedTest
	@CsvSource({ "static, 1", "static, 4", "continuous, 4" })
	void aRepeatedPromptOpensLikeTheFirst(String schedule, int parallel) throws Exception {
		start(schedule, parallel);
		for (int i = 0; i < 3; i++)
			assertOpens(stream(PROMPT, true).get(20, TimeUnit.SECONDS), true);
	}

	@ParameterizedTest
	@CsvSource({ "static, 4", "continuous, 4" })
	void requestsAnsweredTogetherEachOpenTheirOwnReply(String schedule, int parallel) throws Exception {
		start(schedule, parallel);
		var replies = Stream.of("one", "two", "three").map(p -> stream(p, true)).toList();
		for (var reply : replies)
			assertOpens(reply.get(20, TimeUnit.SECONDS), true);
	}

	@ParameterizedTest
	@CsvSource({ "static, 1", "static, 4", "continuous, 4" })
	void theOptOutKeepsTheRoleAndDropsTheNotice(String schedule, int parallel) throws Exception {
		start(schedule, parallel);
		for (int i = 0; i < 2; i++)
			assertOpens(stream(PROMPT, false).get(20, TimeUnit.SECONDS), false);
	}

	private static void assertOpens(List<String> chunks, boolean disclosure) {
		assertThat(chunks).last().isEqualTo("data: [DONE]");
		assertThat(chunks.getFirst()).contains("\"role\":\"assistant\"");
		assertThat(chunks.getFirst().contains(AiDisclosure.FIELD_NAME)).isEqualTo(disclosure);
		assertThat(chunks.stream().skip(1)).noneMatch(c -> c.contains("\"role\"") || c.contains(AiDisclosure.FIELD_NAME));
	}

	private CompletableFuture<List<String>> stream(String prompt, boolean disclosure) {
		String body = """
				{"model":"m","messages":[{"role":"user","content":"%s"}],"max_tokens":4,"temperature":0,"stream":true,
				"x_juno_disclosure":%s}""".formatted(prompt, disclosure);
		return http.sendAsync(HttpRequest.newBuilder(URI.create("http://localhost:" + PORT + "/v1/chat/completions"))
				.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body)).build(),
				HttpResponse.BodyHandlers.ofString())
				.thenApply(r -> r.body().lines().filter(l -> l.startsWith("data: ")).toList());
	}

	private void start(String schedule, int parallel) {
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), new KvTrackingPipeline(true),
				new KVCacheManager(new GpuKVCache(64L * 1024 * 1024), new CpuKVCache(256)));
		var registry = new ModelRegistry(ShardPlanner.create());
		registry.register(ModelDescriptor.of("m", "llama", 22, 2048, 1000, 32, QuantizationType.Q4_K_M, "/models/m.gguf"),
				List.of(new NodeDescriptor("n1", "localhost", 9092, 4 * GB, 4 * GB, NodeStatus.READY, 1.0,
						Instant.now(), Instant.now())));
		registry.markLoaded("m");
		scheduler = new RequestScheduler(64, loop, parallel == 1 ? BatchConfig.disabled() : BatchConfig.of(parallel, 200),
				ServeScheduleOptions.parse(schedule));
		server = new InferenceApiServer(scheduler, registry, "BE");
		server.start(PORT);
	}
}
