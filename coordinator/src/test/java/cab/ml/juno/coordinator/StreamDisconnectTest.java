package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import cab.ml.juno.coordinator.GenerationCancelTest.CountingPipeline;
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

/** Generation ends soon after a streaming client closes its connection, over real HTTP. */
class StreamDisconnectTest {

	private static final int PORT = 28197;
	private static final long GB = 1024L * 1024 * 1024;
	private static final CountingPipeline PIPELINE = new CountingPipeline();
	private static InferenceApiServer server;

	@BeforeAll
	static void startServer() {
		PIPELINE.stepMillis = 5;
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), PIPELINE,
				new KVCacheManager(new GpuKVCache(64L * 1024 * 1024), new CpuKVCache(256)));
		var registry = new ModelRegistry(ShardPlanner.create());
		registry.register(ModelDescriptor.of("m", "llama", 22, 2048, 1000, 32, QuantizationType.Q4_K_M, "/models/m.gguf"),
				List.of(new NodeDescriptor("n1", "localhost", 9092, 4 * GB, 4 * GB, NodeStatus.READY, 1.0,
						Instant.now(), Instant.now())));
		registry.markLoaded("m");
		server = new InferenceApiServer(new RequestScheduler(64, loop), registry, "BE");
		server.start(PORT);
	}

	@AfterAll
	static void stopServer() {
		if (server != null)
			server.stop();
	}

	@ParameterizedTest
	@CsvSource(delimiter = '|', value = {
			"/v1/chat/completions | {'model':'m','messages':[{'role':'user','content':'hi'}],'max_tokens':1500,'stream':true}",
			"/v1/chat/completions | {'model':'m','messages':[{'role':'user','content':'hi'}],'max_tokens':1500,'stream':true,'n':3}",
			"/v1/inference/stream | {'modelId':'m','messages':[{'role':'user','content':'hi'}],'sampling':{'maxTokens':1500}}" },
			quoteCharacter = '`')
	void generationStopsWhenTheClientLeaves(String path, String json) throws Exception {
		byte[] body = json.replace('\'', '"').getBytes(StandardCharsets.UTF_8);
		try (Socket s = new Socket("localhost", PORT)) {
			s.setSoTimeout(10_000);
			s.getOutputStream().write(("POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
					+ "Content-Length: " + body.length + "\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
			s.getOutputStream().write(body);
			BufferedReader in = new BufferedReader(new InputStreamReader(s.getInputStream(), StandardCharsets.UTF_8));
			assertThat(in.readLine()).contains("200");
			for (int tokens = 0; tokens < 5;)
				if (in.readLine().startsWith("data: "))
					tokens++;
		}
		PIPELINE.assertGoesIdle();
	}
}
