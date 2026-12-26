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
package cab.ml.juno.retrieval;

import java.util.List;
import java.util.Objects;

/**
 * Keyword and vector search over one set of passages, in one JVM. {@link #add} embeds a passage with
 * {@link Embedder#embedDocument} and indexes it both ways; {@link #search} builds the rankings the {@link Mode} asks
 * for, fuses them by reciprocal rank, fuses a reranker's order in when one is set, and returns
 * {@link RetrieverOptions#keep()} hits.
 *
 * <p>A passage the embedding model refuses (longer than its input) is refused with the passage id and nothing of it is
 * indexed; text is never cut silently. Not safe for writes concurrent with searches, like the indexes.
 */
public final class Retriever {

	private final Embedder embedder;
	private final KeywordIndex keyword;
	private final VectorIndex vector;
	private final Reranker reranker;
	private final RetrieverOptions options;

	private Retriever(Builder b) {
		this.embedder = b.embedder;
		this.keyword = b.keyword != null ? b.keyword : Indexes.keyword();
		this.vector = b.vector != null ? b.vector : Indexes.vector(b.embedder.modelId());
		this.reranker = b.reranker;
		this.options = b.options;
		Vectors.requireSameModel(vector.modelId(), embedder.modelId());
	}

	public static Builder builder(Embedder embedder) {
		return new Builder(embedder);
	}

	public void add(Passage passage) {
		float[] v;
		try {
			v = embedder.embedDocument(passage.text());
		} catch (IllegalArgumentException e) {
			throw new IllegalArgumentException("passage " + passage.id() + " was refused by " + embedder.modelId() + ": "
					+ e.getMessage() + " (split it smaller, for example with Chunker's word limit)", e);
		}
		vector.add(passage, v);
		try {
			keyword.add(passage);
		} catch (RuntimeException e) {
			vector.delete(passage.id());
			throw e;
		}
	}

	/** Deletes the passage from both indexes; {@code true} when it was there. */
	public boolean delete(String id) {
		boolean v = vector.delete(id);
		boolean k = keyword.delete(id);
		return v || k;
	}

	public List<Hit> search(String query) {
		int c = options.candidates();
		Mode mode = options.mode() == Mode.AUTO ? QueryShape.hasIdentifier(query) ? Mode.HYBRID : Mode.VECTOR
				: options.mode();
		List<Hit> ranked = switch (mode) {
		case VECTOR -> vector.search(embedder.modelId(), embedder.embedQuery(query), c);
		case KEYWORD -> keyword.search(query, c);
		default -> Fusion.rrf(options.rrfK(),
				List.of(vector.search(embedder.modelId(), embedder.embedQuery(query), c), keyword.search(query, c)), c);
		};
		if (reranker != null && !ranked.isEmpty())
			ranked = Fusion.rrf(options.rrfK(), List.of(ranked, reranker.rerank(query, ranked)), c);
		return ranked.size() <= options.keep() ? ranked : List.copyOf(ranked.subList(0, options.keep()));
	}

	/** Live passages. */
	public int size() {
		return vector.size();
	}

	public RetrieverOptions options() {
		return options;
	}

	public static final class Builder {
		private final Embedder embedder;
		private KeywordIndex keyword;
		private VectorIndex vector;
		private Reranker reranker;
		private RetrieverOptions options = RetrieverOptions.defaults();

		private Builder(Embedder embedder) {
			this.embedder = Objects.requireNonNull(embedder, "embedder");
		}

		/** The keyword index; default {@link Indexes#keyword()}. */
		public Builder keywordIndex(KeywordIndex index) {
			this.keyword = index;
			return this;
		}

		/** The vector index, of the embedder's model; default {@link Indexes#vector(String)}. */
		public Builder vectorIndex(VectorIndex index) {
			this.vector = index;
			return this;
		}

		/** A reranker whose order is fused with the mode's; none by default. */
		public Builder reranker(Reranker r) {
			this.reranker = r;
			return this;
		}

		public Builder options(RetrieverOptions o) {
			this.options = Objects.requireNonNull(o, "options");
			return this;
		}

		public Retriever build() {
			return new Retriever(this);
		}
	}
}
