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
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;

import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.node.EmbeddingPooling;
import cab.ml.juno.node.PoolingMode;
import cab.ml.juno.node.TextEncoder;
import cab.ml.juno.tokenizer.Tokenizer;
import io.javalin.http.Context;

/**
 * {@code POST /v1/embeddings} for a dedicated embedding model ({@link TextEncoder}): one encode per input, the
 * model's own pooling unless {@code x_juno_pooling} names another, unit length unless
 * {@code x_juno_normalize: false}, and {@code dimensions} where the model publishes truncation sizes.
 *
 * <p>An input longer than the model's context answers 400 {@code context_length_exceeded} naming the limit;
 * nothing is truncated. The inputs of one request are encoded together ({@link TextEncoder#encodeBatch}), each
 * with the result it would get alone. Runs on the request's own virtual thread, outside the generation scheduler.
 */
public final class EncoderEmbeddingsHandler {

	private static final Logger log = Logger.getLogger(EncoderEmbeddingsHandler.class.getName());
	private static final ObjectMapper JSON = new ObjectMapper();

	private final TextEncoder encoder;
	private final Tokenizer tokenizer;
	private final String modelId;
	private final List<Integer> dimensions;
	private final AtomicBoolean warnedModelName = new AtomicBoolean(false);

	/**
	 * @param modelId    the id requests and responses use
	 * @param dimensions truncation sizes the model publishes (empty: {@code dimensions} is refused)
	 */
	public EncoderEmbeddingsHandler(TextEncoder encoder, Tokenizer tokenizer, String modelId, List<Integer> dimensions) {
		this.encoder = encoder;
		this.tokenizer = tokenizer;
		this.modelId = modelId;
		this.dimensions = List.copyOf(dimensions);
	}

	public String modelId() {
		return modelId;
	}

	public TextEncoder encoder() {
		return encoder;
	}

	public void handleEmbeddings(Context ctx) {
		EmbeddingsHandler.EmbeddingsRequest body;
		try {
			body = JSON.readValue(ctx.body(), EmbeddingsHandler.EmbeddingsRequest.class);
		} catch (Exception e) {
			EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request",
					"Invalid request body: " + e.getMessage(), null);
			return;
		}
		List<String> inputs;
		try {
			inputs = EmbeddingsHandler.parseInput(body.input());
		} catch (IllegalArgumentException e) {
			EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request", e.getMessage(), "input");
			return;
		}
		PoolingMode pooling;
		try {
			pooling = body.xJunoPooling() != null ? PoolingMode.parse(body.xJunoPooling()) : encoder.config().pooling();
		} catch (IllegalArgumentException e) {
			EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request", e.getMessage(), "x_juno_pooling");
			return;
		}
		boolean normalize = body.xJunoNormalize() == null || body.xJunoNormalize();
		Integer dims = body.dimensions();
		if (dims != null) {
			String refusal = dimensionsRefusal(dims, normalize);
			if (refusal != null) {
				EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request", refusal, "dimensions");
				return;
			}
		}
		if (body.model() != null && !body.model().isBlank() && !body.model().equals(modelId)
				&& warnedModelName.compareAndSet(false, true))
			log.warning("POST /v1/embeddings asked for model '" + body.model() + "'; this server serves '" + modelId
					+ "' only and answers with it");

		int limit = encoder.config().contextLength();
		List<int[]> tokenized = new ArrayList<>(inputs.size());
		long promptTokens = 0;
		for (int i = 0; i < inputs.size(); i++) {
			int[] ids = tokenizer.encode(inputs.get(i));
			if (ids.length > limit) {
				EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "context_length_exceeded",
						"input " + i + " has " + ids.length + " tokens; " + modelId + " reads at most " + limit
								+ " tokens per input (special tokens included). Split the text; it is never truncated.",
						"input");
				return;
			}
			tokenized.add(ids);
			promptTokens += ids.length;
		}
		List<float[]> out = new ArrayList<>(inputs.size());
		for (float[][] hidden : encoder.encodeBatch(tokenized)) {
			float[] pooled = EmbeddingPooling.pool(hidden, pooling);
			out.add(dims != null ? EmbeddingVectors.truncate(pooled, dims)
					: normalize ? EmbeddingVectors.normalize(pooled) : pooled);
		}
		EmbeddingsHandler.respond(ctx, out, modelId, promptTokens);
	}

	/** Why {@code dimensions} is refused, or {@code null} when it is accepted. */
	String dimensionsRefusal(int dims, boolean normalize) {
		if (dimensions.isEmpty())
			return "dimensions is not supported by " + modelId + ": it publishes no truncation sizes";
		if (!dimensions.contains(dims))
			return "dimensions " + dims + " is not one of " + modelId + "'s sizes " + dimensions;
		if (!normalize)
			return "dimensions cannot be combined with x_juno_normalize: false: the truncation recipe ends at unit length";
		return null;
	}
}
