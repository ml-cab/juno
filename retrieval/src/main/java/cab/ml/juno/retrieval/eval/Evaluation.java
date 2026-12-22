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
package cab.ml.juno.retrieval.eval;

import java.time.Clock;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import cab.ml.juno.retrieval.Embedder;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Indexes;
import cab.ml.juno.retrieval.KeywordIndex;
import cab.ml.juno.retrieval.Mode;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.Reranker;
import cab.ml.juno.retrieval.Retriever;
import cab.ml.juno.retrieval.RetrieverOptions;
import cab.ml.juno.retrieval.VectorIndex;

/**
 * Scores retrieval on questions with known answers, on a corpus of your own. The corpus is embedded and indexed once;
 * each arm (a {@link Mode}, with or without the reranker) then searches through a {@link Retriever} over those indexes,
 * so the figures are those an application gets. For each question the rank of the first answering passage among the
 * {@code candidates} is kept, and top-1, top-5 and mean reciprocal rank follow.
 *
 * <pre>
 * Report r = Evaluation.builder(embedder, passages).set("support", QuestionSets.readTsv(file))
 *         .arm(Mode.VECTOR, false).arm(Mode.AUTO, false).build().run();
 * HtmlReport.write(r, Path.of("report.html"));
 * </pre>
 */
public final class Evaluation {

	private record Arm(Mode mode, boolean reranked) {
		String label() {
			return mode.name() + (reranked ? "+R" : "");
		}
	}

	private final Embedder embedder;
	private final List<Passage> corpus;
	private final Reranker reranker;
	private final Map<String, List<Question>> sets;
	private final List<Arm> arms;
	private final int candidates;
	private final int rrfK;
	private final String title;
	private final Map<String, String> notes;
	private final Clock clock;
	private final boolean fitWhileIndexing;

	private Evaluation(Builder b) {
		this.embedder = b.embedder;
		this.corpus = List.copyOf(b.corpus);
		this.reranker = b.reranker;
		this.sets = new LinkedHashMap<>(b.sets);
		this.arms = List.copyOf(b.arms);
		this.candidates = b.candidates;
		this.rrfK = b.rrfK;
		this.title = b.title;
		this.notes = new LinkedHashMap<>(b.notes);
		this.clock = b.clock;
		this.fitWhileIndexing = b.fitWhileIndexing;
		if (sets.isEmpty() || arms.isEmpty())
			throw new IllegalArgumentException("an evaluation needs at least one question set and one arm");
		if (reranker == null && arms.stream().anyMatch(Arm::reranked))
			throw new IllegalArgumentException("a reranked arm needs a reranker");
	}

	public static Builder builder(Embedder embedder, List<Passage> corpus) {
		return new Builder(embedder, corpus);
	}

	/** The questions no passage of the corpus answers: fix them (or the corpus) before running. */
	public List<Question> validate() {
		List<Question> out = new ArrayList<>();
		for (List<Question> set : sets.values())
			for (Question q : set)
				if (corpus.stream().noneMatch(q::answers))
					out.add(q);
		return out;
	}

	public Report run() {
		VectorIndex vector = Indexes.vector(embedder.modelId());
		KeywordIndex keyword = Indexes.keyword();
		List<Passage> indexed = new ArrayList<>(corpus.size());
		for (Passage p : corpus)
			index(p, vector, keyword, indexed);
		Map<String, String> reportNotes = new LinkedHashMap<>(notes);
		if (fitWhileIndexing)
			reportNotes.put("fitted while indexing", corpus.size() + " -> " + indexed.size() + " passages");
		List<Report.Result> results = new ArrayList<>();
		for (Arm arm : arms) {
			Retriever.Builder rb = Retriever.builder(embedder).keywordIndex(keyword).vectorIndex(vector)
					.options(new RetrieverOptions(candidates, candidates, rrfK, arm.mode()));
			if (arm.reranked())
				rb.reranker(reranker);
			Retriever retriever = rb.build();
			for (Map.Entry<String, List<Question>> set : sets.entrySet()) {
				List<Question> qs = set.getValue();
				int[] ranks = new int[qs.size()];
				for (int i = 0; i < qs.size(); i++)
					ranks[i] = rank(qs.get(i), retriever.search(qs.get(i).text()));
				results.add(Report.Result.of(set.getKey(), arm.label(), ranks));
			}
		}
		return new Report(title, embedder.modelId(), indexed.size(), candidates, clock.instant(), reportNotes, sets,
				arms.stream().map(Arm::label).toList(), results);
	}

	/**
	 * Embeds and indexes one passage. With {@link Builder#fitWhileIndexing}, a passage the embedder refuses is split in two
	 * by words ({@code ~1}, {@code ~2}) until each part fits, so every indexed part is embedded once.
	 */
	private void index(Passage p, VectorIndex vector, KeywordIndex keyword, List<Passage> indexed) {
		float[] v;
		try {
			v = embedder.embedDocument(p.text());
		} catch (IllegalArgumentException e) {
			String[] w = p.text().split("\\s+");
			if (fitWhileIndexing && w.length >= 2) {
				int half = w.length / 2;
				index(new Passage(p.id() + "~1", p.source(), String.join(" ", java.util.Arrays.copyOfRange(w, 0, half))), vector,
						keyword, indexed);
				index(new Passage(p.id() + "~2", p.source(), String.join(" ", java.util.Arrays.copyOfRange(w, half, w.length))),
						vector, keyword, indexed);
				return;
			}
			throw new IllegalArgumentException("passage " + p.id() + " was refused by " + embedder.modelId() + ": "
					+ e.getMessage() + " (fit the corpus first, or set fitWhileIndexing)", e);
		}
		vector.add(p, v);
		keyword.add(p);
		indexed.add(p);
	}

	static int rank(Question q, List<Hit> hits) {
		for (int i = 0; i < hits.size(); i++)
			if (q.answers(hits.get(i).passage()))
				return i + 1;
		return 0;
	}

	public static final class Builder {
		private final Embedder embedder;
		private final List<Passage> corpus;
		private Reranker reranker;
		private final Map<String, List<Question>> sets = new LinkedHashMap<>();
		private final List<Arm> arms = new ArrayList<>();
		private int candidates = 20;
		private int rrfK = 60;
		private String title = "Retrieval evaluation";
		private final Map<String, String> notes = new LinkedHashMap<>();
		private Clock clock = Clock.systemUTC();
		private boolean fitWhileIndexing;

		private Builder(Embedder embedder, List<Passage> corpus) {
			this.embedder = Objects.requireNonNull(embedder, "embedder");
			this.corpus = Objects.requireNonNull(corpus, "corpus");
		}

		public Builder reranker(Reranker r) {
			this.reranker = r;
			return this;
		}

		/** A named question set; sets are reported in the order added. */
		public Builder set(String name, List<Question> questions) {
			sets.put(name, List.copyOf(questions));
			return this;
		}

		/** An arm to score: a mode, with the reranker's order fused in or not. */
		public Builder arm(Mode mode, boolean reranked) {
			arms.add(new Arm(mode, reranked));
			return this;
		}

		/** How deep each ranking goes, and how far a rank is counted (default 20). */
		public Builder candidates(int c) {
			if (c < 1)
				throw new IllegalArgumentException("candidates must be >= 1, got " + c);
			this.candidates = c;
			return this;
		}

		public Builder rrfK(int k) {
			this.rrfK = k;
			return this;
		}

		public Builder title(String t) {
			this.title = Objects.requireNonNull(t, "title");
			return this;
		}

		/** A line for the report's header (the corpus, how it was fitted, the reranker's model). */
		public Builder note(String key, String value) {
			notes.put(key, value);
			return this;
		}

		public Builder clock(Clock c) {
			this.clock = Objects.requireNonNull(c, "clock");
			return this;
		}

		/**
		 * Split passages the embedder refuses while indexing, embedding each part once, instead of failing (default
		 * {@code false}). Use {@link Fitting} instead when several models must see the same passages.
		 */
		public Builder fitWhileIndexing(boolean fit) {
			this.fitWhileIndexing = fit;
			return this;
		}

		public Evaluation build() {
			return new Evaluation(this);
		}
	}
}
