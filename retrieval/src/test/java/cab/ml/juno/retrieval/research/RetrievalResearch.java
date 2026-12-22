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
package cab.ml.juno.retrieval.research;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.retrieval.Chunker;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Mode;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.PlayerEmbedder;
import cab.ml.juno.retrieval.PlayerReranker;
import cab.ml.juno.retrieval.eval.Evaluation;
import cab.ml.juno.retrieval.eval.Fitting;
import cab.ml.juno.retrieval.eval.HtmlReport;
import cab.ml.juno.retrieval.eval.Question;
import cab.ml.juno.retrieval.eval.QuestionSets;
import cab.ml.juno.retrieval.eval.Report;

/**
 * Measures keyword search, vector search and their fusion on Juno's own documentation, with two frozen question sets:
 * plain prose, and questions whose answer hinges on an exact identifier. Not a test: run it on purpose. A thin caller of
 * {@link Evaluation}: it writes {@code eval-<model>.txt}, {@code .tsv} and {@code .html} per embedding model.
 *
 * <pre>
 * java ... RetrievalResearch &lt;documentation dir&gt; &lt;output dir&gt; [validate | rerank]
 * </pre>
 *
 * Without an option: arms VECTOR, KEYWORD, HYBRID and AUTO. With {@code rerank}: AUTO, plain and with
 * {@code bge-reranker-base}'s order fused in. With {@code validate}: only the check that every question has an answering
 * passage, no model loaded.
 */
public final class RetrievalResearch {

	static final String[] MODELS = { "all-minilm-l6-v2", "nomic-embed-text-v1.5" };
	static final String RERANKER = "bge-reranker-base";
	/** Words per passage: 200 gave a 564-token passage, over all-minilm-l6-v2's 512; 150 keeps both models in range. */
	static final int WORDS = 150;

	public static void main(String[] args) throws Exception {
		Path docs = Path.of(args[0]);
		Path out = Path.of(args[1]);
		String option = args.length > 2 ? args[2] : "";
		Files.createDirectories(out);
		List<Passage> corpus = corpus(docs);
		Map<String, List<Question>> sets = new LinkedHashMap<>();
		sets.put("prose", questions("prose.tsv"));
		sets.put("identifiers", questions("identifiers.tsv"));
		List<String> notes = new ArrayList<>();
		notes.add(corpus.size() + " passages of at most " + WORDS + " words from " + docs.getFileName());

		if (option.equals("validate")) {
			List<Question> missing = builder(NO_MODEL, corpus, sets, notes, null).arm(Mode.VECTOR, false).build().validate();
			System.out.println(missing.isEmpty() ? "every question has an answering passage" : "no answer: " + missing);
			if (!missing.isEmpty())
				throw new IllegalStateException(missing.size() + " question(s) have no answering passage");
			return;
		}
		ModelStore store = ModelStore.open();
		{
			// one corpus for every arm and model: passages the strictest model refuses are halved until they fit
			SupportedModel strictest = store.catalog().byId(MODELS[0]);
			try (JunoPlayer fit = JunoPlayer.builder(store.ensure(strictest, System.out)).build()) {
				PlayerEmbedder e = PlayerEmbedder.of(strictest, fit);
				Fitting.Result r = Fitting.fit(corpus, e::embedDocument);
				corpus = r.passages();
				notes.add("fitted to " + MODELS[0] + ": " + r.before() + " -> " + r.after() + " passages");
			}
		}
		JunoPlayer reranker = option.equals("rerank")
				? JunoPlayer.builder(store.ensure(store.catalog().byId(RERANKER), System.out)).build()
				: null;
		if (reranker != null) {
			// the reranker reads query and passage together: fit every passage beside the longest question
			PlayerReranker rr = PlayerReranker.of(reranker);
			String longest = sets.values().stream().flatMap(List::stream).map(Question::text)
					.max(java.util.Comparator.comparingInt(String::length)).orElseThrow();
			Fitting.Result r = Fitting.fit(corpus, t -> rr.rerank(longest, List.of(new Hit(new Passage("fit", "", t), 0))));
			corpus = r.passages();
			notes.add("fitted to " + RERANKER + " beside the longest question: " + r.before() + " -> " + r.after());
		}

		for (String modelId : MODELS) {
			SupportedModel entry = store.catalog().byId(modelId);
			try (JunoPlayer player = JunoPlayer.builder(store.ensure(entry, System.out)).build()) {
				Evaluation.Builder b = builder(PlayerEmbedder.of(entry, player), corpus, sets, notes,
						reranker == null ? null : PlayerReranker.of(reranker));
				if (reranker == null)
					b.arm(Mode.VECTOR, false).arm(Mode.KEYWORD, false).arm(Mode.HYBRID, false).arm(Mode.AUTO, false);
				else
					b.arm(Mode.AUTO, false).arm(Mode.AUTO, true).note("reranker", RERANKER);
				long t = System.nanoTime();
				Report r = b.build().run();
				System.out.printf("%s: %.1f s%n", modelId, (System.nanoTime() - t) / 1e9);
				String name = "eval-" + modelId + (reranker == null ? "" : "-rerank");
				Files.writeString(out.resolve(name + ".txt"), r.toText());
				Files.writeString(out.resolve(name + ".tsv"), r.toTsv());
				HtmlReport.write(r, out.resolve(name + ".html"));
				System.out.println(r.toText());
			}
		}
		if (reranker != null)
			reranker.close();
	}

	/** For the validate option: validation reads passages and questions only, it never embeds. */
	static final cab.ml.juno.retrieval.Embedder NO_MODEL = new cab.ml.juno.retrieval.Embedder() {
		@Override
		public String modelId() {
			return "none";
		}

		@Override
		public float[] embedQuery(String text) {
			throw new UnsupportedOperationException("validate embeds nothing");
		}

		@Override
		public float[] embedDocument(String text) {
			throw new UnsupportedOperationException("validate embeds nothing");
		}

		@Override
		public float[] embedRaw(String text) {
			throw new UnsupportedOperationException("validate embeds nothing");
		}
	};

	static Evaluation.Builder builder(cab.ml.juno.retrieval.Embedder embedder, List<Passage> corpus,
			Map<String, List<Question>> sets, List<String> notes, PlayerReranker reranker) {
		Evaluation.Builder b = Evaluation.builder(embedder, corpus).title("Retrieval on Juno's documentation");
		sets.forEach(b::set);
		for (int i = 0; i < notes.size(); i++)
			b.note(i == 0 ? "corpus" : "fitting " + i, notes.get(i));
		if (reranker != null)
			b.reranker(reranker);
		return b;
	}

	static List<Passage> corpus(Path docs) throws IOException {
		List<Path> files;
		try (Stream<Path> s = Files.list(docs)) {
			files = s.filter(p -> p.getFileName().toString().startsWith("part")).flatMap(dir -> {
				try {
					return Files.list(dir);
				} catch (IOException e) {
					throw new IllegalStateException(e);
				}
			}).filter(p -> p.toString().endsWith(".md")).sorted().toList();
		}
		List<Passage> out = new ArrayList<>();
		for (Path f : files) {
			String rel = docs.relativize(f).toString().replace('\\', '/');
			for (Passage p : Chunker.chunks(rel, Files.readString(f), WORDS))
				out.add(new Passage(p.id(), rel, p.text()));
		}
		return out;
	}

	static List<Question> questions(String name) throws IOException {
		try (InputStream in = RetrievalResearch.class.getResourceAsStream("/research/" + name)) {
			return QuestionSets.readTsv(in, name);
		}
	}
}
