package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;

import cab.ml.juno.coordinator.InferenceApiServer.ApiSampling;
import cab.ml.juno.coordinator.OpenAiChatHandler.OaiChatCompletionRequest;
import cab.ml.juno.coordinator.SamplingFieldOptions.ChoicesStream;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.LogitBias;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * logit_bias has to reach the sampling parameters from every request shape, and
 * every shape the sampler could not honour has to be refused before a request
 * is queued: a bias that parses and is then dropped is a silent no-op.
 */
@DisplayName("logit_bias on the request surfaces")
class LogitBiasRequestFieldTest {

	private static final ObjectMapper MAPPER = new ObjectMapper();
	private static final int VOCAB = 1000;

	private OpenAiChatHandler chatHandler;
	private InferenceApiServer nativeServer;

	@BeforeEach
	void setUp() {
		var kvCache = new KVCacheManager(new GpuKVCache(64 * 1024 * 1024), new CpuKVCache(1000));
		var loop = new GenerationLoop(new SimpleTokenizer(), Sampler.create(), new StubInferencePipeline(), kvCache);
		var scheduler = new RequestScheduler(8, loop);
		var registry = new ModelRegistry(ShardPlanner.create());
		chatHandler = new OpenAiChatHandler(scheduler, registry, ms -> {
		});
		nativeServer = new InferenceApiServer(scheduler, registry, "BE");
	}

	private static OaiChatCompletionRequest chatBody(String json) throws Exception {
		return MAPPER.readValue(json, OaiChatCompletionRequest.class);
	}

	private static String withBias(String biasJson) {
		return "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logit_bias\":" + biasJson + "}";
	}

	private static JsonNode entries(int n) {
		ObjectNode o = MAPPER.createObjectNode();
		for (int i = 0; i < n; i++)
			o.put(Integer.toString(i), 1.0);
		return o;
	}

	@Test
	@DisplayName("a valid bias reaches the sampling parameters with string ids parsed to ints")
	void aValidBiasReachesSamplingParams() throws Exception {
		var body = chatBody(withBias("{\"42\": -100, \"7\": 5.5}"));

		LogitBias bias = chatHandler.buildSamplingParams(body, new String[0], null, VOCAB).logitBias();

		assertThat(bias.size()).isEqualTo(2);
		assertThat(bias.tokenId(0)).isEqualTo(7);
		assertThat(bias.bias(0)).isEqualTo(5.5f);
		assertThat(bias.tokenId(1)).isEqualTo(42);
		assertThat(bias.bias(1)).isEqualTo(-100f);
	}

	@Test
	@DisplayName("an absent or empty bias leaves the parameters exactly as before")
	void absentBiasIsNone() throws Exception {
		var absent = chatBody("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
		var empty = chatBody(withBias("{}"));

		assertThat(chatHandler.buildSamplingParams(absent, new String[0], null, VOCAB).logitBias())
				.isSameAs(LogitBias.NONE);
		assertThat(chatHandler.buildSamplingParams(empty, new String[0], null, VOCAB).logitBias())
				.isSameAs(LogitBias.NONE);
	}

	@Test
	@DisplayName("an id at or above the vocabulary size is refused naming logit_bias")
	void idAtVocabSizeIsRefused() throws Exception {
		var body = chatBody(withBias("{\"" + VOCAB + "\": 1}"));

		assertThatThrownBy(() -> chatHandler.buildSamplingParams(body, new String[0], null, VOCAB))
				.isInstanceOf(LogitBiasField.InvalidLogitBiasException.class).hasMessageContaining("logit_bias")
				.hasMessageContaining(Integer.toString(VOCAB));
	}

	@Test
	@DisplayName("malformed keys and values are refused")
	void malformedShapesAreRefused() throws Exception {
		for (String bad : new String[] { "[1,2]", "{\"abc\": 1}", "{\"-3\": 1}", "{\"3\": \"x\"}", "{\"3\": 101}",
				"\"x\"" }) {
			var body = chatBody(withBias(bad));
			assertThatThrownBy(() -> chatHandler.buildSamplingParams(body, new String[0], null, VOCAB))
					.as(bad).isInstanceOf(LogitBiasField.InvalidLogitBiasException.class)
					.hasMessageContaining("logit_bias");
		}
	}

	@Test
	@DisplayName("301 entries under the default limit are refused; 300 pass")
	void entryLimitIsEnforced() {
		assertThat(LogitBiasField.parse(entries(300), 300, VOCAB).size()).isEqualTo(300);
		assertThatThrownBy(() -> LogitBiasField.parse(entries(301), 300, VOCAB))
				.isInstanceOf(LogitBiasField.InvalidLogitBiasException.class).hasMessageContaining("300")
				.hasMessageContaining("--max-bias-entries");
	}

	@Test
	@DisplayName("any entry under --max-bias-entries 0 is refused; an empty map still passes")
	void zeroTurnsTheFieldOff() throws Exception {
		chatHandler.setSamplingFieldOptions(SamplingFieldOptions.of(0, 16, ChoicesStream.INTERLEAVED));
		var body = chatBody(withBias("{\"1\": 1}"));

		assertThatThrownBy(() -> chatHandler.buildSamplingParams(body, new String[0], null, VOCAB))
				.isInstanceOf(LogitBiasField.InvalidLogitBiasException.class).hasMessageContaining("turned off");
		assertThat(chatHandler.buildSamplingParams(chatBody(withBias("{}")), new String[0], null, VOCAB).logitBias()
				.isEmpty()).isTrue();
	}

	@Test
	@DisplayName("the native surface carries logitBias too and checks it the same way")
	void nativeSurfaceCarriesLogitBias() throws Exception {
		JsonNode bias = MAPPER.readTree("{\"5\": -100}");
		var sampling = new ApiSampling(0.0f, 1, 1.0f, 8, null, "NORMAL", bias);

		assertThat(nativeServer.buildSamplingParams(sampling, VOCAB).logitBias().tokenId(0)).isEqualTo(5);
		assertThatThrownBy(() -> nativeServer.buildSamplingParams(sampling, 5))
				.isInstanceOf(LogitBiasField.InvalidLogitBiasException.class).hasMessageContaining("logitBias");
	}
}
