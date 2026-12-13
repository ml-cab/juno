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
package cab.ml.juno.player;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import cab.ml.juno.coordinator.RerankApiServer;
import cab.ml.juno.coordinator.RerankHandler;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.RerankEncoder;
import cab.ml.juno.node.UnsupportedModelException;
import cab.ml.juno.tokenizer.PairTokenizer;
import cab.ml.juno.tokenizer.UnigramTokenizer;

/**
 * A loaded reranker (cross-encoder): its encoder with the classification head, its pair tokenizer and the id it
 * is served under. One place for the console, the REST server and {@link JunoPlayer}.
 */
public final class RerankModel {

	/** One document's place in a ranking: its index in the request and its raw relevance logit. */
	public record Ranked(int index, float score) {
	}

	private final String modelId;
	private final RerankEncoder encoder;
	private final PairTokenizer tokenizer;

	private RerankModel(String modelId, RerankEncoder encoder, PairTokenizer tokenizer) {
		this.modelId = modelId;
		this.encoder = encoder;
		this.tokenizer = tokenizer;
	}

	/**
	 * @throws UnsupportedModelException when the file is not a supported reranker, or its vocabulary has no pair
	 *                                   form Juno builds ({@code t5} only in this release)
	 */
	public static RerankModel load(Path file, String modelId) throws IOException {
		RerankEncoder encoder = RerankEncoder.load(file);
		PairTokenizer tokenizer;
		try (GgufReader r = GgufReader.open(file)) {
			String vocab = r.metaString("tokenizer.ggml.model");
			if (!"t5".equals(vocab))
				throw new UnsupportedModelException(file.getFileName() + " is a reranker with a '" + vocab
						+ "' vocabulary; rerankers with a SentencePiece-Unigram (t5) vocabulary are supported in this release");
			tokenizer = UnigramTokenizer.load(r);
		}
		return new RerankModel(modelId, encoder, tokenizer);
	}

	/** Loads {@code file} under the id of its entry in Juno's model list, else under the file name. */
	public static RerankModel load(Path file) throws IOException {
		var entry = cab.ml.juno.player.models.ModelCatalog.bundled().byFile(file.getFileName().toString())
				.filter(m -> m.capability().equals("rerank"));
		return load(file, entry.map(m -> m.id()).orElse(EncoderModel.idFromFile(file)));
	}

	public String modelId() {
		return modelId;
	}

	public RerankEncoder encoder() {
		return encoder;
	}

	public PairTokenizer tokenizer() {
		return tokenizer;
	}

	/**
	 * Every document scored against the query, highest first (equal scores in input order), as
	 * {@code POST /v1/rerank} returns them.
	 *
	 * @throws IllegalArgumentException when the query or a document is blank, there are no documents, or a
	 *                                  query/document pair is longer than the model's context (never truncated)
	 */
	public List<Ranked> rerank(String query, List<String> documents) {
		if (query == null || query.isBlank())
			throw new IllegalArgumentException("query must not be blank");
		if (documents == null || documents.isEmpty())
			throw new IllegalArgumentException("documents must not be empty");
		int limit = encoder.contextLength();
		List<int[]> pairs = new ArrayList<>(documents.size());
		for (int i = 0; i < documents.size(); i++) {
			String d = documents.get(i);
			if (d == null || d.isBlank())
				throw new IllegalArgumentException("document " + i + " is blank");
			int[] ids = tokenizer.encodePair(query, d);
			if (ids.length > limit)
				throw new IllegalArgumentException("document " + i + " with the query has " + ids.length + " tokens; "
						+ modelId + " reads at most " + limit + " tokens per query/document pair (special tokens included)");
			pairs.add(ids);
		}
		float[] scores = encoder.score(pairs);
		List<Ranked> out = new ArrayList<>(scores.length);
		for (int i = 0; i < scores.length; i++)
			out.add(new Ranked(i, scores[i]));
		out.sort((a, b) -> {
			int c = Float.compare(b.score(), a.score());
			return c != 0 ? c : Integer.compare(a.index(), b.index());
		});
		return List.copyOf(out);
	}

	/** A REST server for this model; add routes, then start it. */
	public RerankApiServer apiServer() {
		return new RerankApiServer(new RerankHandler(encoder, tokenizer, modelId));
	}
}
