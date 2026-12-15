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

import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.logging.Level;
import java.util.logging.Logger;

import io.javalin.Javalin;
import io.javalin.http.Context;

/**
 * The model store over REST, for the models of one {@link ModelStore}'s list:
 * <ul>
 * <li>{@code GET /v1/store/models}: every model with its state;</li>
 * <li>{@code GET /v1/store/models/{id}}: one model;</li>
 * <li>{@code POST /v1/store/models/{id}/download}: 200 when the model is already verified, else 202 and a
 * verified download in the background (one at a time, in the order asked);</li>
 * <li>{@code DELETE /v1/store/models/{id}}: deletes the model's file from the store's directory; 409 while it
 * downloads.</li>
 * </ul>
 * A model's {@code state} is {@code absent}, {@code present} (a file of the right name and size, not hashed yet),
 * {@code verified}, {@code downloading} (with {@code received} bytes) or {@code failed} (with {@code error}). An id
 * the list does not hold answers 404. Register with {@code InferenceApiServer.addRoutes(new
 * ModelStoreRoutes(store)::register)}.
 */
public final class ModelStoreRoutes {

	private static final Logger log = Logger.getLogger(ModelStoreRoutes.class.getName());
	private static final PrintStream DISCARD = new PrintStream(OutputStream.nullOutputStream());

	private final ModelStore store;
	private final Map<String, String> failures = new ConcurrentHashMap<>();
	private final Map<String, Boolean> downloading = new ConcurrentHashMap<>();
	private final ExecutorService downloads = Executors.newSingleThreadExecutor(r -> {
		Thread t = new Thread(r, "juno-model-download");
		t.setDaemon(true);
		return t;
	});

	public ModelStoreRoutes(ModelStore store) {
		this.store = store;
	}

	/**
	 * Registers the routes for Juno's own list in the default directory on {@code server}, before it starts.
	 *
	 * @throws java.io.UncheckedIOException when the directory's {@code verified.json} cannot be read
	 */
	public static void attach(cab.ml.juno.coordinator.InferenceApiServer server) {
		ModelStore store;
		try {
			store = ModelStore.open();
		} catch (IOException e) {
			throw new java.io.UncheckedIOException(
					"cannot open the model store at " + ModelStore.defaultDir() + ": " + e.getMessage(), e);
		}
		server.addRoutes(new ModelStoreRoutes(store)::register);
	}

	/** {@link #attach(cab.ml.juno.coordinator.InferenceApiServer)} for the server of an embedding model. */
	public static void attach(cab.ml.juno.coordinator.EncoderApiServer server) {
		ModelStore store;
		try {
			store = ModelStore.open();
		} catch (IOException e) {
			throw new java.io.UncheckedIOException(
					"cannot open the model store at " + ModelStore.defaultDir() + ": " + e.getMessage(), e);
		}
		server.addRoutes(new ModelStoreRoutes(store)::register);
	}

	/** {@link #attach(cab.ml.juno.coordinator.InferenceApiServer)} for the server of a reranker. */
	public static void attach(cab.ml.juno.coordinator.RerankApiServer server) {
		ModelStore store;
		try {
			store = ModelStore.open();
		} catch (IOException e) {
			throw new java.io.UncheckedIOException(
					"cannot open the model store at " + ModelStore.defaultDir() + ": " + e.getMessage(), e);
		}
		server.addRoutes(new ModelStoreRoutes(store)::register);
	}

	public void register(Javalin app) {
		app.get("/v1/store/models", this::list);
		app.get("/v1/store/models/{id}", ctx -> ctx.json(describe(model(ctx))));
		app.post("/v1/store/models/{id}/download", this::download);
		app.delete("/v1/store/models/{id}", this::delete);
		app.exception(UnknownModel.class, (e, ctx) -> error(ctx, 404, "NOT_FOUND", e.getMessage()));
	}

	private void list(Context ctx) {
		Map<String, Object> body = new LinkedHashMap<>();
		body.put("object", "list");
		body.put("dir", store.dir().toString());
		body.put("default_model", store.catalog().defaultModel());
		body.put("data", store.catalog().models().stream().map(this::describe).toList());
		ctx.json(body);
	}

	private void download(Context ctx) {
		SupportedModel m = model(ctx);
		if (downloading.containsKey(m.id())) {
			ctx.status(202).json(describe(m));
			return;
		}
		if (store.verified(m)) {
			ctx.status(200).json(describe(m));
			return;
		}
		failures.remove(m.id());
		downloading.put(m.id(), Boolean.TRUE);
		downloads.submit(() -> {
			try {
				log.info(() -> "Model store: fetching " + m.id());
				store.ensure(m, DISCARD);
				log.info(() -> "Model store: " + m.id() + " verified");
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				failures.put(m.id(), "interrupted");
			} catch (IOException | RuntimeException e) {
				log.log(Level.WARNING, "Model store: " + m.id() + " failed", e);
				failures.put(m.id(), e.getMessage() != null ? e.getMessage() : e.getClass().getName());
			} finally {
				downloading.remove(m.id());
			}
		});
		ctx.status(202).json(describe(m));
	}

	private void delete(Context ctx) throws IOException {
		SupportedModel m = model(ctx);
		if (downloading.containsKey(m.id())) {
			error(ctx, 409, "CONFLICT", m.id() + " is downloading; delete it when the download has ended");
			return;
		}
		failures.remove(m.id());
		store.remove(m);
		ctx.json(describe(m));
	}

	private SupportedModel model(Context ctx) {
		String id = ctx.pathParam("id");
		if (!store.catalog().contains(id))
			throw new UnknownModel("Model '" + id + "' is not in the model store's list; listed: "
					+ store.catalog().models().stream().map(SupportedModel::id).toList());
		return store.catalog().byId(id);
	}

	Map<String, Object> describe(SupportedModel m) {
		Map<String, Object> d = new LinkedHashMap<>();
		d.put("id", m.id());
		d.put("object", "store.model");
		d.put("title", m.title());
		d.put("file", m.file());
		d.put("bytes", m.bytes());
		d.put("sha256", m.sha256());
		d.put("checkout", store.catalog().checkout(m));
		d.put("default", m.id().equals(store.catalog().defaultModel()));
		describeCapability(m, d);
		if (m.companion() != null)
			d.put("companion", Map.of("file", m.companionFile(), "bytes", m.companion().bytes(), "sha256", m.companion().sha256()));
		Path present = store.present(m);
		if (downloading.containsKey(m.id())) {
			d.put("state", "downloading");
			d.put("received", partSize(m));
		} else if (failures.containsKey(m.id())) {
			d.put("state", "failed");
			d.put("error", failures.get(m.id()));
		} else if (present == null) {
			d.put("state", "absent");
		} else {
			d.put("state", store.verified(m) ? "verified" : "present");
		}
		if (present != null)
			d.put("path", present.toString());
		return d;
	}

	private long partSize(SupportedModel m) {
		try {
			Path part = store.dir().resolve(m.file() + ".part");
			return Files.exists(part) ? Files.size(part) : 0;
		} catch (IOException e) {
			return 0;
		}
	}

	/** Downloads still queued or running, by id; for tests. */
	List<String> pending() {
		return List.copyOf(downloading.keySet());
	}

	/** The native API's {@code ApiError}. */
	private static void error(Context ctx, int status, String code, String message) {
		ctx.status(status).json(Map.of("code", status, "error", code, "message", message, "timestamp",
				java.time.Instant.now().toString()));
	}

	private static final class UnknownModel extends RuntimeException {
		private static final long serialVersionUID = 1L;

		UnknownModel(String message) {
			super(message);
		}
	}

	/** {@code capability}, and for an embedding model its pooling, truncation sizes and prefixes (when set). */
	void describeCapability(SupportedModel m, Map<String, Object> d) {
		d.put("capability", m.capability());
		if (!m.capability().equals("embedding"))
			return;
		d.put("pooling", m.pooling());
		d.put("dimensions", m.dimensions());
		if (m.queryPrefix() != null)
			d.put("query_prefix", m.queryPrefix());
		if (m.documentPrefix() != null)
			d.put("document_prefix", m.documentPrefix());
	}
}
