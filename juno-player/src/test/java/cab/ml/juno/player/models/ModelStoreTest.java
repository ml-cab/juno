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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.sun.net.httpserver.HttpServer;

import cab.ml.juno.player.HfGgufFetcher;

class ModelStoreTest {

	static final byte[] GOOD = "the real model bytes".getBytes(StandardCharsets.UTF_8);
	private HttpServer server;
	private int requests;

	@AfterEach
	void stop() {
		if (server != null)
			server.stop(0);
	}

	/** A list whose one repository is a local server answering the model's checkout path with {@code body}. */
	private ModelCatalog serving(byte[] body) throws IOException {
		server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		server.createContext("/acme/m/resolve/abc123/m.gguf", ex -> {
			requests++;
			ex.sendResponseHeaders(200, body.length);
			try (OutputStream os = ex.getResponseBody()) {
				os.write(body);
			}
		});
		server.start();
		return catalog("http://127.0.0.1:" + server.getAddress().getPort());
	}

	static ModelCatalog catalog(String url) {
		return new ModelCatalog("LOCAL", "m", List.of(new ModelRepository("LOCAL", "test repository", url)),
				List.of(model()));
	}

	static ModelStore store(Path dir, List<Path> readOnly, ModelCatalog catalog) throws IOException {
		return new ModelStore(dir, readOnly, catalog,
				r -> new HfGgufFetcher(HttpClient.newHttpClient(), r.url(), Path.of("unused")));
	}

	private static ModelStore store(Path dir, ModelCatalog catalog) throws IOException {
		return store(dir, List.of(), catalog);
	}

	static SupportedModel model() {
		try {
			String sha = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(GOOD));
			return new SupportedModel("m", "test model", "LOCAL", "acme/m", "abc123", "m.gguf", GOOD.length, sha);
		} catch (Exception e) {
			throw new IllegalStateException(e);
		}
	}

	private static PrintStream quiet() {
		return new PrintStream(new ByteArrayOutputStream());
	}

	@Test
	void aCompanionIsDownloadedBesideTheModelUnderItsLocalNameVerifiedAndRemovedWithIt(@TempDir Path tmp) throws Exception {
		byte[] weights = "the published weights".getBytes(StandardCharsets.UTF_8);
		serving(GOOD);
		server.createContext("/pub/m/resolve/def456/model.safetensors", ex -> {
			ex.sendResponseHeaders(200, weights.length);
			try (OutputStream os = ex.getResponseBody()) {
				os.write(weights);
			}
		});
		SupportedModel base = model();
		SupportedModel m = new SupportedModel(base.id(), base.title(), base.repository(), base.repo(), base.revision(),
				base.file(), base.bytes(), base.sha256(), null, "rerank", null, null, null, null,
				new SupportedModel.Companion("pub/m", "def456", "model.safetensors", weights.length,
						HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(weights))));
		ModelCatalog c = new ModelCatalog("LOCAL", "m",
				List.of(new ModelRepository("LOCAL", "test repository", "http://127.0.0.1:" + server.getAddress().getPort())),
				List.of(m));
		Path dir = tmp.resolve("models");
		ModelStore store = store(dir, c);

		assertThat(store.ensure(m, quiet())).isEqualTo(dir.resolve("m.gguf"));
		assertThat(Files.readAllBytes(dir.resolve("m.safetensors"))).isEqualTo(weights);
		assertThat(dir.resolve("model.safetensors")).doesNotExist();
		assertThat(store.verified(m)).isTrue();
		Files.delete(dir.resolve("m.safetensors"));
		assertThat(store.verified(m)).as("a model without its companion is not verified").isFalse();
		store.ensure(m, quiet());
		assertThat(store.remove(m)).isTrue();
		assertThat(dir.resolve("m.gguf")).doesNotExist();
		assertThat(dir.resolve("m.safetensors")).doesNotExist();
	}

	@Test
	void aLocalCopyWithTheWrongHashIsReplacedByAVerifiedDownload(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Files.write(dir.resolve("m.gguf"), new byte[GOOD.length]);
		ModelStore store = store(dir, serving(GOOD));

		assertThat(store.present(model())).isEqualTo(dir.resolve("m.gguf"));
		Path got = store.ensure(model(), quiet());

		assertThat(got).isEqualTo(dir.resolve("m.gguf"));
		assertThat(Files.readAllBytes(got)).isEqualTo(GOOD);
		assertThat(store.verified(model())).isTrue();
	}

	@Test
	void aDownloadWhoseHashIsWrongIsRefusedAndDeleted(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		ModelStore store = store(dir, serving("tampered model bytes".getBytes(StandardCharsets.UTF_8)));

		assertThatThrownBy(() -> store.ensure(model(), quiet())).isInstanceOf(IOException.class)
				.hasMessageContaining("SHA-256");
		assertThat(dir.resolve("m.gguf")).doesNotExist();
	}

	@Test
	void aVerifiedPresentFileIsUsedWithoutDownloading(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Files.write(dir.resolve("m.gguf"), GOOD);

		assertThat(store(dir, serving(new byte[0])).ensureDefault(quiet())).isEqualTo(dir.resolve("m.gguf"));
		assertThat(requests).isZero();
	}

	@Test
	void aReadOnlyDirectoryIsLookedInFirstAndNeverWritten(@TempDir Path tmp) throws Exception {
		Path mine = Files.createDirectories(tmp.resolve("mine"));
		Files.write(mine.resolve("m.gguf"), GOOD);
		Path dir = tmp.resolve("cache");
		ModelStore store = store(dir, List.of(mine), serving(new byte[0]));

		assertThat(store.ensure(model(), quiet())).isEqualTo(mine.resolve("m.gguf"));
		assertThat(requests).isZero();
		assertThat(mine.resolve(VerifiedModels.FILE)).doesNotExist();
		assertThat(store.remove(model())).isFalse();
		assertThat(mine.resolve("m.gguf")).exists();
	}

	@Test
	void removeDeletesTheFileAndForgetsItsHash(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		ModelStore store = store(dir, serving(GOOD));
		store.ensure(model(), quiet());

		assertThat(store.remove(model())).isTrue();
		assertThat(store.present(model())).isNull();
		assertThat(store.verified(model())).isFalse();
		assertThat(VerifiedModels.read(dir).files()).isEmpty();
		assertThat(VerifiedModels.read(dir).models()).containsKey("m");
	}

	@Test
	void verifiedHashesNothingAndIsFalseForAnUnhashedFile(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Files.write(dir.resolve("m.gguf"), GOOD);
		assertThat(store(dir, serving(GOOD)).verified(model())).isFalse();
		assertThat(dir.resolve(VerifiedModels.FILE)).doesNotExist();
	}

	@Test
	void theModelDirectoryIsTheCacheRootAndFollowsTheProperty() {
		String before = System.getProperty(HfGgufFetcher.DIR_PROPERTY);
		try {
			System.clearProperty(HfGgufFetcher.DIR_PROPERTY);
			if (System.getenv(HfGgufFetcher.DIR_ENV) == null)
				assertThat(ModelStore.defaultDir())
						.isEqualTo(Path.of(System.getProperty("user.home"), ".cache", "juno", "models"));
			System.setProperty(HfGgufFetcher.DIR_PROPERTY, "/srv/models");
			assertThat(ModelStore.defaultDir()).isEqualTo(Path.of("/srv/models"));
			assertThat(HfGgufFetcher.defaultCacheDir()).isEqualTo(Path.of("/srv/models"));
		} finally {
			if (before == null)
				System.clearProperty(HfGgufFetcher.DIR_PROPERTY);
			else
				System.setProperty(HfGgufFetcher.DIR_PROPERTY, before);
		}
	}

	@Test
	void verifiedJsonListsEveryModelWithItsRepositoryAndTheDefaults(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		ModelCatalog catalog = serving(GOOD);
		store(dir, catalog).ensure(model(), quiet());

		VerifiedModels v = VerifiedModels.read(dir);
		assertThat(v.defaultModel()).isEqualTo("m");
		assertThat(v.defaultRepository()).isEqualTo("LOCAL");
		assertThat(v.repositories()).containsOnlyKeys("LOCAL");
		VerifiedModels.Model m = v.models().get("m");
		assertThat(m.sha256()).isEqualTo(model().sha256());
		assertThat(m.checkout()).isEqualTo(catalog.checkout(model()));
		assertThat(v.files()).containsKey(dir.resolve("m.gguf").toAbsolutePath().normalize().toString());
	}

	@Test
	void theEarlierPathKeyedFormatIsReadSoAKnownFileIsNotHashedAgain(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Path file = dir.resolve("m.gguf");
		Files.write(file, GOOD);
		long mtime = Files.getLastModifiedTime(file).toMillis();
		Files.writeString(dir.resolve(VerifiedModels.FILE), "{\"" + file.toAbsolutePath().normalize() + "\":{\"size\":"
				+ GOOD.length + ",\"modifiedMillis\":" + mtime + ",\"sha256\":\"" + model().sha256() + "\"}}");
		ByteArrayOutputStream log = new ByteArrayOutputStream();

		assertThat(store(dir, serving(new byte[0])).ensure(model(), new PrintStream(log))).isEqualTo(file);
		assertThat(log.toString()).doesNotContain("Verifying");
	}

	@Test
	void modelsAnotherListNamedStay(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		new VerifiedModels(null, null, null, Map.of("other", new VerifiedModels.Model("HF", "o.gguf", 1, "0".repeat(64), "u")),
				null).write(dir);
		store(dir, serving(GOOD)).ensure(model(), quiet());
		assertThat(VerifiedModels.read(dir).models()).containsKeys("other", "m");
	}

	@Test
	void presentWritesNothing(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		assertThat(store(dir, serving(GOOD)).present(model())).isNull();
		assertThat(dir).doesNotExist();
	}
}
