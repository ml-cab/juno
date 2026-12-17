package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import com.sun.net.httpserver.HttpServer;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * An embedder reaches context shifting through the facade: a client made with
 * {@link JunoHttpClient#withContextShift} sends the opt-in on both REST shapes;
 * a plain client sends nothing, leaving the server default.
 */
@DisplayName("JunoHttpClient - per-request LoRA adapters")
class JunoHttpClientLorasTest {

	private HttpServer server;
	private final List<String> bodies = new CopyOnWriteArrayList<>();
	private JunoHttpClient client;

	@BeforeEach
	void startStub() throws IOException {
		server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		server.createContext("/v1/inference", exchange -> respond(exchange, "{\"text\":\"ok\"}"));
		server.createContext("/v1/chat/completions",
				exchange -> respond(exchange, "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}"));
		server.start();
		client = new JunoHttpClient(URI.create("http://127.0.0.1:" + server.getAddress().getPort()));
	}

	@AfterEach
	void stopStub() {
		if (server != null)
			server.stop(0);
	}

	private void respond(com.sun.net.httpserver.HttpExchange exchange, String body) throws IOException {
		bodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
		byte[] out = body.getBytes(StandardCharsets.UTF_8);
		exchange.getResponseHeaders().add("Content-Type", "application/json");
		exchange.sendResponseHeaders(200, out.length);
		try (OutputStream os = exchange.getResponseBody()) {
			os.write(out);
		}
	}

	private String lastBody() {
		assertThat(bodies).isNotEmpty();
		return bodies.get(bodies.size() - 1);
	}

	@Test
	@DisplayName("withLoras sends loras on native and x_juno_loras on chat completions; other settings kept")
	void lorasAreSent() throws Exception {
		cab.ml.juno.lora.LoraSelection sel = cab.ml.juno.lora.LoraSelection.of(List.of(
				new cab.ml.juno.lora.LoraSelection.Entry("billing", 1f), new cab.ml.juno.lora.LoraSelection.Entry("tone", 0.5f)));
		JunoHttpClient c = client.withLoras(sel).withSession("s1").withContextShift(true);
		c.blockingInference("m", List.of(ChatMessage.user("hi")), 4);
		assertThat(lastBody()).contains("\"loras\":[{\"name\":\"billing\",\"scale\":1.0},{\"name\":\"tone\",\"scale\":0.5}]")
				.contains("\"contextShift\":true");
		c.blockingOpenAiChat("m", List.of(ChatMessage.user("hi")), 4, 0f);
		assertThat(lastBody()).contains("\"x_juno_loras\":[{\"name\":\"billing\",\"scale\":1.0}")
				.contains("\"x_juno_session_id\":\"s1\"");
		client.blockingOpenAiChat("m", List.of(ChatMessage.user("hi")), 4, 0f);
		assertThat(lastBody()).doesNotContain("x_juno_loras");
	}
}
