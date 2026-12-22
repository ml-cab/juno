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

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.RerankModel;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.retrieval.Bm25Index;
import cab.ml.juno.retrieval.Chunker;
import cab.ml.juno.retrieval.ExactVectorIndex;
import cab.ml.juno.retrieval.Fusion;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.QueryShape;

/**
 * Measures keyword search, vector search and their fusion on Juno's own documentation, with two frozen question sets:
 * plain prose, and questions whose answer hinges on an exact identifier. Not a test: run it on purpose.
 *
 * <pre>
 * java ... RetrievalResearch &lt;documentation dir&gt; &lt;output dir&gt; [rerank]
 * </pre>
 *
 * Arms: V vector, K keyword (BM25), H fusion of both (RRF, k 60), A automatic (H when the query holds an identifier,
 * else V). With {@code rerank}, only A is scored, plain and with its candidates reranked by {@code bge-reranker-base}, fused with
 * A's order, as the private RAG showcase does.
 */
public final class RetrievalResearch {

	static final String[] MODELS = { "all-minilm-l6-v2", "nomic-embed-text-v1.5" };
	static final String RERANKER = "bge-reranker-base";
	static final int CANDIDATES = 20;
	static final int RRF_K = 60;
	/** Words per passage: 200 gave a 564-token passage, over all-minilm-l6-v2's 512; 150 keeps both models in range. */
	static final int WORDS = 150;

	record Question(String text, List<String> files, String marker) {
		boolean answers(Passage p) {
			return files.contains(p.source()) && p.text().contains(marker);
		}
	}

	public static void main(String[] args) throws Exception {
		Path docs = Path.of(args[0]);
		Path out = Path.of(args[1]);
		boolean rerank = args.length > 2 && args[2].equals("rerank");
		boolean validateOnly = args.length > 2 && args[2].equals("validate");
		Files.createDirectories(out);
		List<Passage> corpus = corpus(docs);
		Map<String, List<Question>> sets = new LinkedHashMap<>();
		sets.put("prose", questions("prose.tsv"));
		sets.put("identifiers", questions("identifiers.tsv"));
		try (PrintStream report = new PrintStream(Files.newOutputStream(out.resolve(rerank ? "report-rerank.txt" : "report.txt")),
				true, StandardCharsets.UTF_8)) {
			Tee log = new Tee(report);
			log.println("corpus: " + corpus.size() + " passages from " + docs);
			validate(corpus, sets, log);
			if (validateOnly)
				return;
			ModelStore store = ModelStore.open();
			// one corpus for every arm and model: passages the strictest model refuses are halved until they fit
			SupportedModel strictest = store.catalog().byId(MODELS[0]);
			try (JunoPlayer fit = JunoPlayer.builder(store.ensure(strictest, System.out)).build()) {
				int before = corpus.size();
				String prefix = strictest.documentPrefix() == null ? "" : strictest.documentPrefix();
				corpus = fit(text -> fit.embed(prefix + text), corpus);
				log.println("fitted to " + MODELS[0] + ": " + before + " -> " + corpus.size() + " passages");
			}
			JunoPlayer reranker = rerank ? JunoPlayer.builder(store.ensure(store.catalog().byId(RERANKER), System.out)).build() : null;
			if (reranker != null) {
				// the reranker reads query and passage together: fit every passage beside the longest question
				String longest = sets.values().stream().flatMap(List::stream).map(Question::text)
						.max(java.util.Comparator.comparingInt(String::length)).orElseThrow();
				int before = corpus.size();
				corpus = fit(text -> reranker.rerank(longest, List.of(text)), corpus);
				log.println("fitted to " + RERANKER + " beside the longest question: " + before + " -> " + corpus.size() + " passages");
			}
			validate(corpus, sets, log);
			Bm25Index keyword = new Bm25Index();
			corpus.forEach(keyword::add);
			for (String modelId : MODELS) {
				SupportedModel entry = store.catalog().byId(modelId);
				try (JunoPlayer player = JunoPlayer.builder(store.ensure(entry, System.out)).build()) {
					String q = entry.queryPrefix() == null ? "" : entry.queryPrefix();
					String d = entry.documentPrefix() == null ? "" : entry.documentPrefix();
					ExactVectorIndex vectors = vectors(player, corpus, d, out.resolve(modelId + ".vec"));
					for (Map.Entry<String, List<Question>> set : sets.entrySet())
						score(log, modelId, set.getKey(), set.getValue(), keyword, vectors, player, q, reranker);
				}
			}
			if (reranker != null)
				reranker.close();
		}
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

	/** Each passage the check refuses (over a model's input length) is split in two by words, until every part fits. */
	static List<Passage> fit(java.util.function.Consumer<String> check, List<Passage> corpus) {
		List<Passage> out = new ArrayList<>(corpus.size());
		for (Passage p : corpus)
			fitOne(check, p, out);
		return out;
	}

	private static void fitOne(java.util.function.Consumer<String> check, Passage p, List<Passage> out) {
		try {
			check.accept(p.text());
			out.add(p);
		} catch (IllegalArgumentException tooLong) {
			String[] w = p.text().split("\\s+");
			if (w.length < 2)
				throw tooLong;
			int half = w.length / 2;
			fitOne(check, new Passage(p.id() + "~1", p.source(), String.join(" ", java.util.Arrays.copyOfRange(w, 0, half))), out);
			fitOne(check, new Passage(p.id() + "~2", p.source(), String.join(" ", java.util.Arrays.copyOfRange(w, half, w.length))), out);
		}
	}

	static List<Question> questions(String name) throws IOException {
		List<Question> out = new ArrayList<>();
		try (InputStream in = RetrievalResearch.class.getResourceAsStream("/research/" + name)) {
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
				if (line.isBlank())
					continue;
				String[] f = line.split("\t");
				out.add(new Question(f[0], List.of(f[1].split("\\|")), f[2]));
			}
		}
		return out;
	}

	/** Every question needs at least one answering passage; the counts show how specific each marker is. */
	static void validate(List<Passage> corpus, Map<String, List<Question>> sets, Tee log) {
		int missing = 0;
		for (Map.Entry<String, List<Question>> set : sets.entrySet())
			for (Question q : set.getValue()) {
				long n = corpus.stream().filter(q::answers).count();
				log.println(String.format(Locale.ROOT, "  %-11s %3d answering  %s", set.getKey(), n, q.text()));
				missing += n == 0 ? 1 : 0;
			}
		if (missing > 0)
			throw new IllegalStateException(missing + " question(s) have no answering passage");
	}

	static ExactVectorIndex vectors(JunoPlayer player, List<Passage> corpus, String prefix, Path cache) throws IOException {
		long key = 1125899906842597L;
		for (Passage p : corpus)
			key = 31 * key + (prefix + p.id() + p.text()).hashCode();
		List<float[]> vs = null;
		if (Files.exists(cache))
			try (DataInputStream in = new DataInputStream(Files.newInputStream(cache))) {
				if (in.readLong() == key && in.readInt() == corpus.size()) {
					int dims = in.readInt();
					vs = new ArrayList<>(corpus.size());
					for (int i = 0; i < corpus.size(); i++) {
						float[] v = new float[dims];
						for (int j = 0; j < dims; j++)
							v[j] = in.readFloat();
						vs.add(v);
					}
				}
			}
		if (vs == null) {
			long t = System.nanoTime();
			vs = new ArrayList<>(corpus.size());
			for (Passage p : corpus)
				vs.add(player.embed(prefix + p.text()));
			System.out.printf(Locale.ROOT, "embedded %d passages with %s in %.1f s%n", corpus.size(), player.modelId(),
					(System.nanoTime() - t) / 1e9);
			try (DataOutputStream o = new DataOutputStream(Files.newOutputStream(cache))) {
				o.writeLong(key);
				o.writeInt(corpus.size());
				o.writeInt(vs.get(0).length);
				for (float[] v : vs)
					for (float x : v)
						o.writeFloat(x);
			}
		}
		ExactVectorIndex index = new ExactVectorIndex(player.modelId());
		for (int i = 0; i < corpus.size(); i++)
			index.add(corpus.get(i), vs.get(i));
		return index;
	}

	static void score(Tee log, String modelId, String set, List<Question> questions, Bm25Index keyword,
			ExactVectorIndex vectors, JunoPlayer player, String queryPrefix, JunoPlayer reranker) {
		// with a reranker, only the chosen default (A) is scored, plain and reranked (the winner only)
		String[] arms = reranker == null ? new String[] { "V", "K", "H", "A" } : new String[] { "A", "A+R" };
		int[][] ranks = new int[arms.length][questions.size()];
		for (int i = 0; i < questions.size(); i++) {
			Question q = questions.get(i);
			List<Hit> v = vectors.search(player.modelId(), player.embed(queryPrefix + q.text()), CANDIDATES);
			List<Hit> k = keyword.search(q.text(), CANDIDATES);
			List<Hit> h = Fusion.rrf(RRF_K, List.of(v, k), CANDIDATES);
			List<Hit> a = QueryShape.hasIdentifier(q.text()) ? h : v;
			List<List<Hit>> lists = reranker == null ? List.of(v, k, h, a) : List.of(a, reranked(reranker, q.text(), a));
			for (int j = 0; j < arms.length; j++)
				ranks[j][i] = rank(q, lists.get(j));
		}
		log.println(String.format(Locale.ROOT, "%n%s, %s%s (%d questions; rank of the first answering passage, 0 = not in %d)",
				modelId, set, reranker == null ? "" : ", reranked", questions.size(), CANDIDATES));
		log.println(String.format(Locale.ROOT, "  %-4s %6s %6s %6s   %s", "arm", "top-1", "top-5", "MRR", "ranks"));
		for (int j = 0; j < arms.length; j++) {
			int top1 = 0, top5 = 0;
			double mrr = 0;
			StringBuilder rs = new StringBuilder();
			for (int r : ranks[j]) {
				top1 += r == 1 ? 1 : 0;
				top5 += r >= 1 && r <= 5 ? 1 : 0;
				mrr += r == 0 ? 0 : 1.0 / r;
				rs.append(r == 0 ? "-" : String.valueOf(r)).append(' ');
			}
			log.println(String.format(Locale.ROOT, "  %-4s %3d/%-2d %3d/%-2d %6.3f   %s", arms[j], top1, questions.size(), top5,
					questions.size(), mrr / questions.size(), rs.toString().strip()));
		}
	}

	/** The reranker's order fused with the arm's order (RRF), as the private RAG showcase ranks. */
	static List<Hit> reranked(JunoPlayer reranker, String query, List<Hit> candidates) {
		if (candidates.isEmpty())
			return candidates;
		List<RerankModel.Ranked> ranked = reranker.rerank(query, candidates.stream().map(h -> h.passage().text()).toList());
		List<Hit> byReranker = new ArrayList<>();
		for (RerankModel.Ranked r : ranked)
			byReranker.add(new Hit(candidates.get(r.index()).passage(), r.score()));
		return Fusion.rrf(RRF_K, List.of(candidates, byReranker), CANDIDATES);
	}

	static int rank(Question q, List<Hit> hits) {
		for (int i = 0; i < hits.size(); i++)
			if (q.answers(hits.get(i).passage()))
				return i + 1;
		return 0;
	}

	/** Prints to the console and the report. */
	record Tee(PrintStream file) {
		void println(String s) {
			System.out.println(s);
			file.println(s);
		}
	}
}
