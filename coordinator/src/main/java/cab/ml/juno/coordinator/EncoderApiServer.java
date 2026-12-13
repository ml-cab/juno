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
package cab.ml.juno.coordinator;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.logging.Level;
import java.util.logging.Logger;

import io.javalin.Javalin;
import io.javalin.http.Context;

/**
 * The REST server of a dedicated embedding model: {@code POST /v1/embeddings} and the model list. The routes
 * that generate text answer 400 on every request, naming the model, instead of 404:
 * {@code /v1/chat/completions} with the OpenAI error {@code model_is_embedding_only}, {@code /v1/inference} and
 * {@code /v1/inference/stream} with the native error {@code MODEL_IS_EMBEDDING_ONLY}; {@code /v1/rerank} answers
 * {@code model_is_not_reranker}.
 * {@link #addRoutes} takes extra routes (the model store) as {@link InferenceApiServer#addRoutes} does.
 */
public final class EncoderApiServer {

	private static final Logger log = Logger.getLogger(EncoderApiServer.class.getName());

	private final EncoderEmbeddingsHandler embeddings;
	private final List<Consumer<Javalin>> extraRoutes = new ArrayList<>();
	private final long createdEpochSeconds = java.time.Instant.now().getEpochSecond();
	private Javalin app;

	public EncoderApiServer(EncoderEmbeddingsHandler embeddings) {
		this.embeddings = embeddings;
	}

	/** Registers additional routes; call before {@link #start(int)}. */
	public void addRoutes(Consumer<Javalin> registrar) {
		extraRoutes.add(registrar);
	}

	public void start(int port) {
		app = Javalin.create(config -> {
			config.useVirtualThreads = true;
			config.showJavalinBanner = false;
		});
		app.post("/v1/embeddings", embeddings::handleEmbeddings);
		app.post("/v1/rerank", ctx -> RerankHandler.refuseNotReranker(ctx, embeddings.modelId() + " is an embedding model"));
		app.post("/v1/chat/completions", this::refuseChat);
		app.post("/v1/inference", this::refuseNative);
		app.post("/v1/inference/stream", this::refuseNative);
		app.get("/v1/models", ctx -> ctx.json(Map.of("object", "list", "data", List.of(model()))));
		app.get("/v1/models/{modelId}", ctx -> {
			if (embeddings.modelId().equals(ctx.pathParam("modelId")))
				ctx.json(model());
			else
				EmbeddingsHandler.error(ctx, 404, "invalid_request_error", "model_not_found",
						"Model '" + ctx.pathParam("modelId") + "' is not served here; this server serves '"
								+ embeddings.modelId() + "'",
						"model");
		});
		app.exception(Exception.class, (e, ctx) -> {
			log.log(Level.WARNING, "Unhandled exception in " + ctx.method() + " " + ctx.path(), e);
			ctx.status(500).json(Map.of("code", 500, "error", "INTERNAL_ERROR", "message",
					e.getMessage() != null ? e.getMessage() : "Unexpected error"));
		});
		extraRoutes.forEach(r -> r.accept(app));
		app.start(port);
		log.info("EncoderApiServer started on port " + port + " serving " + embeddings.modelId());
	}

	public void stop() {
		if (app != null)
			app.stop();
	}

	private Map<String, Object> model() {
		Map<String, Object> m = new LinkedHashMap<>();
		m.put("id", embeddings.modelId());
		m.put("object", "model");
		m.put("created", createdEpochSeconds);
		m.put("owned_by", "juno");
		m.put("x_juno_capability", "embedding");
		m.put("x_juno_dimensions", embeddings.encoder().config().width());
		m.put("x_juno_context_length", embeddings.encoder().config().contextLength());
		return m;
	}

	private String refusal() {
		return embeddings.modelId() + " is an embedding model: it generates no text. This server answers "
				+ "POST /v1/embeddings only.";
	}

	private void refuseChat(Context ctx) {
		EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "model_is_embedding_only", refusal(), "model");
	}

	private void refuseNative(Context ctx) {
		ctx.status(400).json(Map.of("code", 400, "error", "MODEL_IS_EMBEDDING_ONLY", "message", refusal(), "timestamp",
				java.time.Instant.now().toString()));
	}
}
