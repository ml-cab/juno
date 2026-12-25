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

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.retrieval.Chunker;
import cab.ml.juno.retrieval.Embedder;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Mode;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.PlayerEmbedder;
import cab.ml.juno.retrieval.PlayerReranker;

/**
 * {@code juno ret-eval}: scores retrieval modes on a folder of documents and question sets, and writes the report
 * ({@code report.html}, {@code report.txt}, {@code report.tsv}). Exit code 0 when done, 1 when the evaluation failed
 * (a question no passage answers, an input a model refuses, a missing file), 2 for a usage error.
 */
public final class RetrievalEvalMain {

	static final List<Mode> DEFAULT_MODES = List.of(Mode.VECTOR, Mode.KEYWORD, Mode.HYBRID, Mode.AUTO);

	/** The passages read, and how many files were read and skipped (under a folder starting with {@code _} or {@code .}). */
	record Corpus(List<Passage> passages, int files, int skipped) {
	}

	record Options(Path docs, List<Path> questions, String model, String reranker, List<Mode> modes, int candidates,
			int words, Path out, String queryPrefix, String documentPrefix, boolean validateOnly, boolean help) {
	}

	private RetrievalEvalMain() {
	}

	public static void main(String[] args) {
		System.exit(run(args, System.out, System.err));
	}

	static int run(String[] args, PrintStream out, PrintStream err) {
		Options o;
		try {
			o = parse(args);
		} catch (IllegalArgumentException e) {
			err.println("ret-eval: " + e.getMessage());
			err.println("Run: juno ret-eval --help");
			return 2;
		}
		if (o.help()) {
			out.print(usage());
			return 0;
		}
		try {
			return evaluate(o, out);
		} catch (IllegalArgumentException | IllegalStateException | IOException e) {
			err.println("ret-eval: " + e.getMessage());
			return 1;
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			err.println("ret-eval: interrupted");
			return 1;
		}
	}

	static Options parse(String[] args) {
		Path docs = null, out = Path.of("ret-eval");
		List<Path> questions = new ArrayList<>();
		String model = "all-minilm-l6-v2", reranker = null, queryPrefix = null, documentPrefix = null;
		List<Mode> modes = DEFAULT_MODES;
		int candidates = 20, words = Chunker.MAX_WORDS;
		boolean validateOnly = false, help = false;
		for (int i = 0; i < args.length; i++) {
			String a = args[i];
			switch (a) {
			case "--help", "-h" -> help = true;
			case "--validate" -> validateOnly = true;
			case "--docs" -> docs = Path.of(value(args, i++));
			case "--questions" -> questions.add(Path.of(value(args, i++)));
			case "--model" -> model = value(args, i++);
			case "--reranker" -> reranker = value(args, i++);
			case "--modes" -> modes = modes(value(args, i++));
			case "--candidates" -> candidates = positive("--candidates", value(args, i++));
			case "--words" -> words = positive("--words", value(args, i++));
			case "--out" -> out = Path.of(value(args, i++));
			case "--query-prefix" -> queryPrefix = value(args, i++);
			case "--document-prefix" -> documentPrefix = value(args, i++);
			default -> throw new IllegalArgumentException("unknown argument " + a);
			}
		}
		if (!help) {
			if (docs == null)
				throw new IllegalArgumentException("--docs DIR is required");
			if (questions.isEmpty())
				throw new IllegalArgumentException("--questions FILE is required (one or more)");
		}
		return new Options(docs, List.copyOf(questions), model, reranker, modes, candidates, words, out, queryPrefix,
				documentPrefix, validateOnly, help);
	}

	private static String value(String[] args, int i) {
		if (i + 1 >= args.length || args[i + 1].startsWith("--"))
			throw new IllegalArgumentException(args[i] + " needs a value");
		return args[i + 1];
	}

	private static int positive(String flag, String v) {
		try {
			int n = Integer.parseInt(v);
			if (n >= 1)
				return n;
		} catch (NumberFormatException e) {
			// falls through to the refusal
		}
		throw new IllegalArgumentException(flag + " must be a whole number >= 1, got " + v);
	}

	private static List<Mode> modes(String list) {
		List<Mode> out = new ArrayList<>();
		for (String m : list.split(",")) {
			try {
				out.add(Mode.valueOf(m.strip().toUpperCase(Locale.ROOT)));
			} catch (IllegalArgumentException e) {
				throw new IllegalArgumentException("unknown mode " + m.strip() + "; modes: vector, keyword, hybrid, auto");
			}
		}
		return List.copyOf(out);
	}

	static String usage() {
		return """

				  Usage: juno ret-eval --docs DIR --questions FILE [--questions FILE ...] [options]

				  Scores retrieval modes on your documents with questions whose answers you know, and writes
				  report.html, report.txt and report.tsv.

				    --docs DIR               every .md and .txt file under DIR (not under folders starting with _ or .,
				                             such as _build or .git); passages by ## section or paragraph
				    --questions FILE         a question set: one question per line, three tab-separated fields:
				                             the question, the answering files (paths under DIR, separated by |),
				                             and a phrase of the answering passage; the file name names the set
				    --model ID|PATH          embedding model: a model store id or a GGUF file (default all-minilm-l6-v2)
				    --reranker ID|PATH       also score each mode with this reranker's order fused in
				    --modes LIST             vector, keyword, hybrid, auto (default all four)
				    --candidates N           how deep each ranking goes and ranks are counted (default 20)
				    --words N                most words per passage (default 200); lower it if a passage is refused
				    --out DIR                where the report goes (default ret-eval)
				    --query-prefix TEXT      query prefix for a GGUF file (a store id brings its own)
				    --document-prefix TEXT   document prefix for a GGUF file (a store id brings its own)
				    --validate               only check that every question has an answering passage; no model
				    --help                   this text

				  Exit code: 0 done, 1 the evaluation failed, 2 usage error.

				""";
	}

	static String setName(Path file) {
		String n = file.getFileName().toString();
		return n.endsWith(".tsv") ? n.substring(0, n.length() - 4) : n;
	}

	private static int evaluate(Options o, PrintStream out) throws IOException, InterruptedException {
		Corpus read = corpus(o.docs(), o.words());
		List<Passage> corpus = read.passages();
		// validation needs no model: check every question before anything is loaded
		List<Question> all = new ArrayList<>();
		for (Path q : o.questions())
			all.addAll(QuestionSets.readTsv(q));
		List<Question> missing = all.stream().filter(q -> corpus.stream().noneMatch(q::answers)).toList();
		out.println("ret-eval: " + read.files() + " files read from " + o.docs() + (read.skipped() == 0 ? ""
				: " (" + read.skipped() + " skipped under folders starting with _ or .)") + ", " + corpus.size()
				+ " passages, " + all.size() + " questions");
		if (!missing.isEmpty()) {
			for (Question q : missing)
				out.println("  no answering passage: " + q.text());
			throw new IllegalStateException(missing.size() + " question(s) have no answering passage in " + o.docs());
		}
		if (o.validateOnly()) {
			out.println("ret-eval: every question has an answering passage");
			return 0;
		}
		ModelStore store = ModelStore.open();
		try (JunoPlayer embedPlayer = JunoPlayer.builder(resolve(o.model(), store)).build();
				JunoPlayer rerankPlayer = o.reranker() == null ? null
						: JunoPlayer.builder(resolve(o.reranker(), store)).build()) {
			Embedder embedder = embedder(o, store, embedPlayer);
			PlayerReranker reranker = rerankPlayer == null ? null : PlayerReranker.of(rerankPlayer);
			List<String> notes = new ArrayList<>();
			List<Passage> passages = corpus;
			notes.add(read.files() + " files, " + corpus.size() + " passages of at most " + o.words() + " words");
			if (reranker != null) {
				String longest = all.stream().map(Question::text).max(Comparator.comparingInt(String::length))
						.orElseThrow();
				Fitting.Result r = Fitting.fit(passages,
						t -> reranker.rerank(longest, List.of(new Hit(new Passage("fit", "", t), 0))));
				passages = r.passages();
				notes.add("fitted to the reranker beside the longest question: " + r.after());
				notes.add("reranker " + rerankPlayer.modelId());
			}
			Evaluation.Builder b = Evaluation.builder(embedder, passages).fitWhileIndexing(true).title("Retrieval evaluation of " + o.docs().getFileName())
					.candidates(o.candidates());
			if (reranker != null)
				b.reranker(reranker);
			for (Path q : o.questions())
				b.set(setName(q), QuestionSets.readTsv(q));
			for (Mode m : o.modes()) {
				b.arm(m, false);
				if (reranker != null)
					b.arm(m, true);
			}
			for (int i = 0; i < notes.size(); i++)
				b.note(i == 0 ? "corpus" : "note " + i, notes.get(i));
			Report report = b.build().run();
			Files.createDirectories(o.out());
			Files.writeString(o.out().resolve("report.txt"), report.toText());
			Files.writeString(o.out().resolve("report.tsv"), report.toTsv());
			HtmlReport.write(report, o.out().resolve("report.html"));
			out.print(report.toText());
			out.println("ret-eval: report written to " + o.out().resolve("report.html"));
			return 0;
		}
	}

	private static Path resolve(String spec, ModelStore store) throws IOException, InterruptedException {
		Path file = Path.of(spec);
		if (Files.isRegularFile(file))
			return file;
		return store.ensure(store.catalog().byId(spec), System.out);
	}

	private static Embedder embedder(Options o, ModelStore store, JunoPlayer player) {
		if (o.queryPrefix() != null || o.documentPrefix() != null || Files.isRegularFile(Path.of(o.model())))
			return PlayerEmbedder.withPrefixes(player, o.queryPrefix(), o.documentPrefix());
		SupportedModel entry = store.catalog().byId(o.model());
		return PlayerEmbedder.of(entry, player);
	}

	static Corpus corpus(Path docs, int words) throws IOException {
		if (!Files.isDirectory(docs))
			throw new IllegalArgumentException("--docs " + docs + " is not a directory");
		List<Path> files;
		try (Stream<Path> s = Files.walk(docs)) {
			files = s.filter(Files::isRegularFile).filter(p -> {
				String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
				return n.endsWith(".md") || n.endsWith(".txt");
			}).sorted().toList();
		}
		List<Passage> out = new ArrayList<>();
		int read = 0, skipped = 0;
		for (Path f : files) {
			Path rel = docs.relativize(f);
			if (underSkippedFolder(rel)) {
				skipped++;
				continue;
			}
			read++;
			String name = rel.toString().replace('\\', '/');
			out.addAll(Chunker.chunks(name, Files.readString(f), words));
		}
		return new Corpus(out, read, skipped);
	}

	/** Build output ({@code _build}) and version control ({@code .git}) are not documents. */
	static boolean underSkippedFolder(Path rel) {
		for (int i = 0; i < rel.getNameCount() - 1; i++) {
			String n = rel.getName(i).toString();
			if (n.startsWith("_") || n.startsWith("."))
				return true;
		}
		return false;
	}
}
