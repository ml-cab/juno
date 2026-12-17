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
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.node.PairScorer;
import cab.ml.juno.tokenizer.PairTokenizer;
import io.javalin.http.Context;

/**
 * {@code POST /v1/rerank} for a cross-encoder: scores every document against the query and returns them by score,
 * highest first (equal scores keep request order).
 * <pre>
 * request:  {"model": "...", "query": "...", "documents": ["...", {"text": "..."}], "top_n": 3, "return_documents": false}
 * response: {"object": "list", "model": "...", "results": [{"index": 2, "relevance_score": 7.1, "document": {"text": "..."}}],
 *            "usage": {"prompt_tokens": N, "total_tokens": N}}
 * </pre>
 * {@code relevance_score} is the model's raw logit (higher is more relevant; not a probability). Refused with 400,
 * naming the field: a missing or blank query, no documents, a blank document or one that is neither a string nor
 * {@code {"text": string}}, {@code top_n} below 1, and the embedding-only fields ({@code dimensions},
 * {@code x_juno_pooling}, {@code x_juno_normalize}, {@code encoding_format}). A query/document pair longer than the
 * model's context answers 400 {@code context_length_exceeded} naming the document and the limit; nothing is
 * truncated. Runs on the request's own virtual thread, outside the generation scheduler.
 */
public final class RerankHandler {

	private static final Logger log = Logger.getLogger(RerankHandler.class.getName());
	private static final ObjectMapper JSON = new ObjectMapper();
	private static final List<String> EMBEDDING_FIELDS = List.of("dimensions", "x_juno_pooling", "x_juno_normalize",
			"encoding_format");

	private final PairScorer scorer;
	private final PairTokenizer tokenizer;
	private final String modelId;
	private final AtomicBoolean warnedModelName = new AtomicBoolean(false);

	public RerankHandler(PairScorer scorer, PairTokenizer tokenizer, String modelId) {
		this.scorer = scorer;
		this.tokenizer = tokenizer;
		this.modelId = modelId;
	}

	public String modelId() {
		return modelId;
	}

	public int contextLength() {
		return scorer.contextLength();
	}

	/** A request that passed validation. */
	record Request(String query, List<String> documents, int topN, boolean returnDocuments) {
	}

	/** The parse result: a request, or the refusal's message and field. */
	record Parsed(Request request, String error, String param) {
	}

	public void handleRerank(Context ctx) {
		JsonNode body;
		try {
			body = JSON.readTree(ctx.body());
		} catch (Exception e) {
			EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request",
					"Invalid request body: " + e.getMessage(), null);
			return;
		}
		Parsed p = parse(body);
		if (p.error() != null) {
			EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "invalid_request", p.error(), p.param());
			return;
		}
		String asked = body.path("model").asText("");
		if (!asked.isBlank() && !asked.equals(modelId) && warnedModelName.compareAndSet(false, true))
			log.warning("POST /v1/rerank asked for model '" + asked + "'; this server serves '" + modelId
					+ "' only and answers with it");
		Request r = p.request();
		int limit = scorer.contextLength();
		List<int[]> pairs = new ArrayList<>(r.documents().size());
		long tokens = 0;
		for (int i = 0; i < r.documents().size(); i++) {
			int[] ids = tokenizer.encodePair(r.query(), r.documents().get(i));
			if (ids.length > limit) {
				EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "context_length_exceeded",
						"document " + i + " with the query has " + ids.length + " tokens; " + modelId + " reads at most "
								+ limit + " tokens per query/document pair (special tokens included). Shorten or split "
								+ "the document; it is never truncated.",
						"documents");
				return;
			}
			pairs.add(ids);
			tokens += ids.length;
		}
		float[] scores = scorer.score(pairs);
		ctx.json(response(r, scores, tokens));
	}

	/**
	 * {@code POST /v1/rerank} on a server whose model is not a reranker: 400 {@code model_is_not_reranker}, naming
	 * what the server serves instead.
	 */
	public static void refuseNotReranker(Context ctx, String served) {
		EmbeddingsHandler.error(ctx, 400, "invalid_request_error", "model_is_not_reranker", served
				+ ": POST /v1/rerank needs a reranker (cross-encoder) model, served with ./juno local --model-path <reranker>.",
				"model");
	}

	/** Validates the request body; package-visible for tests. */
	static Parsed parse(JsonNode body) {
		if (body == null || !body.isObject())
			return new Parsed(null, "The request body must be a JSON object", null);
		for (String f : EMBEDDING_FIELDS)
			if (body.has(f))
				return new Parsed(null, f + " applies to embeddings; a reranker returns one relevance score per document",
						f);
		JsonNode q = body.get("query");
		if (q == null || !q.isTextual() || q.asText().isBlank())
			return new Parsed(null, "query must be a non-blank string", "query");
		JsonNode docs = body.get("documents");
		if (docs == null || !docs.isArray() || docs.isEmpty())
			return new Parsed(null, "documents must be a non-empty array", "documents");
		List<String> texts = new ArrayList<>(docs.size());
		for (int i = 0; i < docs.size(); i++) {
			JsonNode d = docs.get(i);
			JsonNode t = d.isObject() ? d.get("text") : d;
			if (t == null || !t.isTextual())
				return new Parsed(null, "documents[" + i + "] must be a string or {\"text\": string}", "documents");
			if (t.asText().isBlank())
				return new Parsed(null, "documents[" + i + "] is blank", "documents");
			texts.add(t.asText());
		}
		int topN = texts.size();
		JsonNode n = body.get("top_n");
		if (n != null && !n.isNull()) {
			if (!n.canConvertToInt() || !n.isIntegralNumber() || n.asInt() < 1)
				return new Parsed(null, "top_n must be an integer of at least 1", "top_n");
			topN = Math.min(n.asInt(), texts.size());
		}
		JsonNode rd = body.get("return_documents");
		if (rd != null && !rd.isNull() && !rd.isBoolean())
			return new Parsed(null, "return_documents must be true or false", "return_documents");
		return new Parsed(new Request(q.asText(), texts, topN, rd != null && rd.asBoolean()), null, null);
	}

	/** Indexes by score, highest first, equal scores in request order; the first {@code topN}. */
	static int[] order(float[] scores, int topN) {
		Integer[] idx = new Integer[scores.length];
		for (int i = 0; i < idx.length; i++)
			idx[i] = i;
		Arrays.sort(idx, (a, b) -> {
			int c = Float.compare(scores[b], scores[a]);
			return c != 0 ? c : Integer.compare(a, b);
		});
		int[] out = new int[topN];
		for (int i = 0; i < topN; i++)
			out[i] = idx[i];
		return out;
	}

	private Map<String, Object> response(Request r, float[] scores, long tokens) {
		List<Map<String, Object>> results = new ArrayList<>(r.topN());
		for (int i : order(scores, r.topN())) {
			Map<String, Object> m = new LinkedHashMap<>();
			m.put("index", i);
			m.put("relevance_score", scores[i]);
			if (r.returnDocuments())
				m.put("document", Map.of("text", r.documents().get(i)));
			results.add(m);
		}
		Map<String, Object> out = new LinkedHashMap<>();
		out.put("object", "list");
		out.put("model", modelId);
		out.put("results", results);
		out.put("usage", Map.of("prompt_tokens", tokens, "total_tokens", tokens));
		return out;
	}
}
