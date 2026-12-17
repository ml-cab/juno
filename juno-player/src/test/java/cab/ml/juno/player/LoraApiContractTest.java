package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.InputStream;
import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * The LoRA training server against both API contracts: the paths it serves are documented, and every field of its
 * answers is a property of the documented schema (required ones present).
 */
@DisplayName("/v1/lora/* against openapi.yaml and juno-api.yaml")
class LoraApiContractTest {

	private static final ObjectMapper JSON = new ObjectMapper();
	private LoraApiServer server;

	@AfterEach
	void stop() {
		if (server != null)
			server.stop();
	}

	static String contract(String name) throws IOException {
		try (InputStream in = LoraApiContractTest.class.getResourceAsStream("/" + name)) {
			assertThat(in).as(name + " on the classpath").isNotNull();
			return new String(in.readAllBytes(), StandardCharsets.UTF_8);
		}
	}

	/** Lines of the component schema {@code name}: from its header to the next schema at the same indent. */
	static List<String> schema(String yaml, String name) {
		List<String> out = new ArrayList<>();
		boolean in = false;
		for (String line : yaml.split("\n")) {
			if (line.equals("    " + name + ":")) {
				in = true;
				continue;
			}
			if (in && line.matches("    \\S.*"))
				break;
			if (in)
				out.add(line);
		}
		assertThat(out).as("schema " + name).isNotEmpty();
		return out;
	}

	static Set<String> properties(List<String> schema) {
		Set<String> out = new LinkedHashSet<>();
		boolean in = false;
		for (String line : schema) {
			if (line.equals("      properties:")) {
				in = true;
				continue;
			}
			if (in && line.matches("      \\S.*"))
				break;
			if (in && line.matches("        [A-Za-z_]+:.*"))
				out.add(line.strip().replaceAll(":.*", ""));
		}
		return out;
	}

	static Set<String> required(List<String> schema) {
		for (String line : schema)
			if (line.startsWith("      required: ["))
				return new LinkedHashSet<>(List.of(line.replaceAll(".*\\[|\\].*", "").split(",\\s*")));
		return Set.of();
	}

	static Set<String> fields(JsonNode node) {
		Set<String> out = new LinkedHashSet<>();
		for (Iterator<String> it = node.fieldNames(); it.hasNext();)
			out.add(it.next());
		return out;
	}

	static void assertMatches(String yaml, String schemaName, JsonNode body) {
		List<String> schema = schema(yaml, schemaName);
		assertThat(properties(schema)).as(schemaName + " properties").containsAll(fields(body));
		assertThat(fields(body)).as(schemaName + " required").containsAll(required(schema));
	}

	private int startWithFakeBackend(boolean profiled) throws IOException {
		LoraDatasetReport report = LoraDatasetReport.of("all-minilm-l6-v2", List.of("a", "b"),
				List.of(new float[] { 1, 0 }, new float[] { 0, 1 }), LoraProfileOptions.defaults());
		server = new LoraApiServer(new LoraApiServer.Backend() {
			@Override
			public LoraTrainingLoop.TrainingResult trainFileQa(List<LoraQaFile.Pair> pairs) {
				return new LoraTrainingLoop.TrainingResult(1.1f, Float.NaN, Float.NaN, 3, -1, 3,
						LoraTrainingLoop.StopReason.TARGET_REACHED, true, null);
			}

			@Override
			public Path save() {
				return Path.of("/tmp/x.lora");
			}

			@Override
			public LoraDatasetReport lastReport() {
				return profiled ? report : null;
			}

			@Override
			public Path profile() {
				return profiled ? Path.of("/tmp/x.profile.json") : null;
			}
		});
		int port;
		try (ServerSocket s = new ServerSocket(0)) {
			port = s.getLocalPort();
		}
		server.start(port);
		return port;
	}

	private static HttpResponse<String> post(int port, String path, String body) throws Exception {
		return HttpClient.newHttpClient().send(HttpRequest.newBuilder(URI.create("http://localhost:" + port + path))
				.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body)).build(),
				HttpResponse.BodyHandlers.ofString());
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "openapi.yaml", "juno-api.yaml" })
	@DisplayName("both paths documented; train, save and error answers match their schemas, with and without a profile")
	void answersMatchTheContract(String contractFile) throws Exception {
		String yaml = contract(contractFile);
		assertThat(yaml).contains("\n  /lora/train-file-qa:\n").contains("\n  /lora/save:\n");
		assertThat(schema(yaml, "LoraTrainResponse")).anyMatch(l -> l.contains(String.join(", ",
				java.util.Arrays.stream(LoraTrainingLoop.StopReason.values()).map(Enum::name).toList())));
		assertThat(properties(schema(yaml, "LoraTrainResponse"))).containsExactly("pairCount", "unitCount",
				"finalTrainLoss", "passCount", "optimizerUpdateCount", "stopReason", "targetReached", "datasetReport");

		for (boolean profiled : new boolean[] { false, true }) {
			int port = startWithFakeBackend(profiled);
			HttpResponse<String> train = post(port, "/v1/lora/train-file-qa", "[{\"Q\":\"q\",\"A\":\"a\"}]");
			assertThat(train.statusCode()).isEqualTo(200);
			JsonNode t = JSON.readTree(train.body());
			assertMatches(yaml, "LoraTrainResponse", t);
			assertThat(t.has("datasetReport")).isEqualTo(profiled);
			if (profiled)
				assertMatches(yaml, "LoraDatasetReportSummary", t.get("datasetReport"));

			HttpResponse<String> save = post(port, "/v1/lora/save", "");
			assertThat(save.statusCode()).isEqualTo(200);
			JsonNode sv = JSON.readTree(save.body());
			assertMatches(yaml, "LoraSaveResponse", sv);
			assertThat(sv.has("profile")).isEqualTo(profiled);

			HttpResponse<String> bad = post(port, "/v1/lora/train-file-qa", "[{\"Q\":\"q\"}]");
			assertThat(bad.statusCode()).isEqualTo(400);
			JsonNode e = JSON.readTree(bad.body());
			assertMatches(yaml, "LoraError", e);
			assertThat(e.get("error").asText()).isEqualTo("BAD_REQUEST");
			assertThat(e.get("message").asText()).contains("\"A\"");
			server.stop();
			server = null;
		}
	}
}
