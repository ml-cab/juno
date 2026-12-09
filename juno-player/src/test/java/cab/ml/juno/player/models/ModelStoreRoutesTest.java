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
package cab.ml.juno.player.models;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;

import io.javalin.Javalin;

class ModelStoreRoutesTest {

	private static final ObjectMapper JSON = new ObjectMapper();
	private final HttpClient http = HttpClient.newHttpClient();
	private HttpServer repository;
	private Javalin app;

	@AfterEach
	void stop() {
		if (app != null)
			app.stop();
		if (repository != null)
			repository.stop(0);
	}

	/** A Juno API serving the store routes over a list whose repository answers with {@code body}. */
	private String serve(Path dir, byte[] body) throws Exception {
		repository = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		repository.createContext("/acme/m/resolve/abc123/m.gguf", ex -> {
			ex.sendResponseHeaders(200, body.length);
			try (OutputStream os = ex.getResponseBody()) {
				os.write(body);
			}
		});
		repository.start();
		ModelCatalog catalog = ModelStoreTest.catalog("http://127.0.0.1:" + repository.getAddress().getPort());
		ModelStoreRoutes routes = new ModelStoreRoutes(ModelStoreTest.store(dir, List.of(), catalog));
		app = Javalin.create();
		routes.register(app);
		app.start(0);
		return "http://127.0.0.1:" + app.port();
	}

	private HttpResponse<String> call(String method, String url) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(url)).method(method, HttpRequest.BodyPublishers.noBody()).build(),
				HttpResponse.BodyHandlers.ofString());
	}

	private JsonNode waitFor(String url, String state) throws Exception {
		for (int i = 0; i < 200; i++) {
			JsonNode n = JSON.readTree(call("GET", url).body());
			if (state.equals(n.get("state").asText()))
				return n;
			Thread.sleep(50);
		}
		throw new AssertionError(url + " never reached " + state);
	}

	@Test
	void theListShowsEveryModelWithItsStateAndTheDirectory(@TempDir Path tmp) throws Exception {
		String base = serve(tmp.resolve("models"), ModelStoreTest.GOOD);

		HttpResponse<String> r = call("GET", base + "/v1/store/models");

		assertThat(r.statusCode()).isEqualTo(200);
		JsonNode body = JSON.readTree(r.body());
		assertThat(body.get("object").asText()).isEqualTo("list");
		assertThat(body.get("default_model").asText()).isEqualTo("m");
		assertThat(body.get("dir").asText()).isEqualTo(tmp.resolve("models").toString());
		JsonNode m = body.get("data").get(0);
		assertThat(m.get("id").asText()).isEqualTo("m");
		assertThat(m.get("state").asText()).isEqualTo("absent");
		assertThat(m.get("default").asBoolean()).isTrue();
		assertThat(m.get("checkout").asText()).endsWith("/acme/m/resolve/abc123/m.gguf");
		assertThat(m.get("capability").asText()).isEqualTo("chat");
		assertThat(m.has("pooling")).isFalse();
	}

	@Test
	void anEmbeddingEntryShowsItsPoolingSizesAndPrefixes() {
		ModelStoreRoutes routes = new ModelStoreRoutes(null);
		java.util.Map<String, Object> d = new java.util.LinkedHashMap<>();
		routes.describeCapability(ModelCatalog.bundled().byId("nomic-embed-text-v1.5"), d);
		assertThat(d).containsEntry("capability", "embedding").containsEntry("pooling", "mean")
				.containsEntry("dimensions", List.of(768, 512, 256, 128, 64))
				.containsEntry("query_prefix", "search_query: ").containsEntry("document_prefix", "search_document: ");
	}

	@Test
	void aDownloadIsAcceptedThenVerifiedThenDeleted(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		String base = serve(dir, ModelStoreTest.GOOD);

		HttpResponse<String> accepted = call("POST", base + "/v1/store/models/m/download");
		assertThat(accepted.statusCode()).isEqualTo(202);
		JsonNode verified = waitFor(base + "/v1/store/models/m", "verified");
		assertThat(verified.get("path").asText()).isEqualTo(dir.resolve("m.gguf").toString());
		assertThat(call("POST", base + "/v1/store/models/m/download").statusCode()).isEqualTo(200);

		HttpResponse<String> deleted = call("DELETE", base + "/v1/store/models/m");
		assertThat(deleted.statusCode()).isEqualTo(200);
		assertThat(JSON.readTree(deleted.body()).get("state").asText()).isEqualTo("absent");
		assertThat(dir.resolve("m.gguf")).doesNotExist();
	}

	@Test
	void aDownloadWhoseHashIsWrongEndsFailedWithItsReason(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		String base = serve(dir, "tampered".getBytes(StandardCharsets.UTF_8));

		assertThat(call("POST", base + "/v1/store/models/m/download").statusCode()).isEqualTo(202);
		JsonNode failed = waitFor(base + "/v1/store/models/m", "failed");

		assertThat(failed.get("error").asText()).contains("SHA-256");
		assertThat(Files.exists(dir.resolve("m.gguf"))).isFalse();
	}

	@Test
	void anIdOutsideTheListIsNotFoundOnEveryRoute(@TempDir Path tmp) throws Exception {
		String base = serve(tmp.resolve("models"), ModelStoreTest.GOOD);

		for (String[] c : new String[][] { { "GET", "/v1/store/models/nope" },
				{ "POST", "/v1/store/models/nope/download" }, { "DELETE", "/v1/store/models/nope" } }) {
			HttpResponse<String> r = call(c[0], base + c[1]);
			assertThat(r.statusCode()).as(c[0] + " " + c[1]).isEqualTo(404);
			JsonNode e = JSON.readTree(r.body());
			assertThat(e.get("error").asText()).isEqualTo("NOT_FOUND");
			assertThat(e.get("message").asText()).contains("nope").contains("[m]");
		}
	}
}
