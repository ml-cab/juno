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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.function.Supplier;

import cab.ml.juno.retrieval.Bm25Index;
import cab.ml.juno.retrieval.ExactVectorIndex;
import cab.ml.juno.retrieval.Fusion;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Passage;

/**
 * The retrieval perf thresholds on synthetic data, no model: median of 5 timed runs after warm-up. Not a test: run it
 * on purpose. Writes {@code results.tsv} (metric, reading, unit, threshold, verdict) to the given directory.
 */
public final class RetrievalBench {

	public static void main(String[] args) throws Exception {
		Path out = Path.of(args.length > 0 ? args[0] : "target/bench");
		Files.createDirectories(out);
		Random r = new Random(42);
		List<String> rows = new ArrayList<>();
		rows.add("metric\treading\tunit\tthreshold\tverdict");

		// BM25: 10,000 passages of 120 words from a 20,000-word vocabulary (Zipf-like by squaring a uniform draw)
		List<Passage> passages = new ArrayList<>();
		long textBytes = 0;
		for (int i = 0; i < 10_000; i++) {
			StringBuilder t = new StringBuilder();
			for (int w = 0; w < 120; w++) {
				double u = r.nextDouble();
				t.append("w").append((int) (u * u * 20_000)).append(' ');
				if (w == 60 && i % 50 == 0)
					t.append("ERR_").append(i).append(' ');
			}
			passages.add(new Passage("p" + i, "f", t.toString()));
			textBytes += t.length();
		}
		long before = usedHeap();
		Bm25Index bm25 = new Bm25Index();
		passages.forEach(bm25::add);
		long heap = usedHeap() - before;
		String[] queries = new String[50];
		for (int q = 0; q < queries.length; q++)
			queries[q] = "w" + r.nextInt(2_000) + " w" + r.nextInt(20_000) + " ERR_" + (q * 50);
		double bm25Ms = median(() -> {
			for (String q : queries)
				bm25.search(q, 20);
			return null;
		}) / queries.length;
		rows.add(row("Bm25Index.search, 10,000 passages, k = 20", bm25Ms, "ms", 2.0, true));
		double heapRatio = (double) heap / textBytes;
		rows.add(row("Bm25Index heap / text bytes", heapRatio, "x", 3.0, true));

		// churn: delete and re-add 10% of passages, compact, compare postings with a fresh index
		for (int i = 0; i < 1_000; i++) {
			Passage p = passages.get(i * 10);
			bm25.delete(p.id());
			bm25.add(p);
		}
		bm25.compact();
		long churnedHeap = usedHeap();
		Bm25Index fresh = new Bm25Index();
		passages.forEach(fresh::add);
		long bothHeap = usedHeap();
		// an update moves a passage to the end of the insertion order, so only tie order may differ: compare id -> score
		rows.add(row("Bm25Index after 10% churn and compact: same scores as a fresh index (1 = yes)",
				sameScores(bm25, fresh, queries) ? 1.0 : 0.0, "x", 1.0, false));
		rows.add(row("Bm25Index heap after 10% churn and compact / fresh heap", (double) (churnedHeap - before)
				/ Math.max(1, bothHeap - churnedHeap), "x", 1.25, true));

		// exact vectors: 100,000 x 768 unit vectors
		int n = 100_000, dims = 768;
		ExactVectorIndex vectors = new ExactVectorIndex("bench");
		for (int i = 0; i < n; i++)
			vectors.add(new Passage("v" + i, "f", ""), unit(r, dims));
		float[][] vq = new float[10][];
		for (int q = 0; q < vq.length; q++)
			vq[q] = unit(r, dims);
		double exactMs = median(() -> {
			for (float[] q : vq)
				vectors.search("bench", q, 20);
			return null;
		}) / vq.length;
		rows.add(row("ExactVectorIndex.search, 100,000 x 768, k = 20", exactMs, "ms", 60.0, true));
		for (int i = 0; i < n / 10; i++)
			vectors.delete("v" + (i * 10));
		int live = vectors.size();
		for (int i = 0; i < n / 10; i++)
			vectors.add(new Passage("v" + (i * 10), "f", ""), unit(r, dims));
		rows.add(row("ExactVectorIndex rows after 10% churn / fresh rows", (double) vectors.size() / n, "x", 1.25, true));
		rows.add("# rows after deleting 10%\t" + live + "\trows\t\t");

		// fusion of two lists of 20
		List<Hit> a = bm25.search(queries[0], 20), b = bm25.search(queries[1], 20);
		double fusionMs = median(() -> {
			for (int i = 0; i < 10_000; i++)
				Fusion.rrf(60, List.of(a, b), 20);
			return null;
		}) / 10_000;
		rows.add(row("Fusion.rrf of two lists of 20", fusionMs, "ms", 0.1, true));

		String host = "host: " + Runtime.getRuntime().availableProcessors() + " CPUs, max heap "
				+ Runtime.getRuntime().maxMemory() / (1 << 20) + " MiB, " + System.getProperty("os.name") + " "
				+ System.getProperty("os.arch") + ", JDK " + System.getProperty("java.version");
		rows.add("# " + host);
		Files.write(out.resolve("results.tsv"), rows);
		rows.forEach(System.out::println);
	}

	private static boolean sameScores(Bm25Index x, Bm25Index y, String[] queries) {
		for (String q : queries)
			if (!scores(x.search(q, 20_000)).equals(scores(y.search(q, 20_000))))
				return false;
		return true;
	}

	private static java.util.Map<String, Double> scores(List<Hit> hits) {
		java.util.Map<String, Double> m = new java.util.HashMap<>();
		for (Hit h : hits)
			m.put(h.passage().id(), h.score());
		return m;
	}

	private static String row(String metric, double reading, String unit, double threshold, boolean atMost) {
		boolean pass = atMost ? reading <= threshold : reading >= threshold;
		return String.format(Locale.ROOT, "%s\t%.4f\t%s\t%s %s\t%s", metric, reading, unit, atMost ? "<=" : ">=", threshold,
				pass ? "PASS" : "MISS");
	}

	/** Median wall time in milliseconds of 5 runs, after 2 warm-up runs. */
	private static double median(Supplier<Void> work) {
		for (int i = 0; i < 2; i++)
			work.get();
		double[] t = new double[5];
		for (int i = 0; i < t.length; i++) {
			long s = System.nanoTime();
			work.get();
			t[i] = (System.nanoTime() - s) / 1e6;
		}
		Arrays.sort(t);
		return t[2];
	}

	private static long usedHeap() {
		for (int i = 0; i < 3; i++)
			System.gc();
		Runtime rt = Runtime.getRuntime();
		return rt.totalMemory() - rt.freeMemory();
	}

	private static float[] unit(Random r, int dims) {
		float[] v = new float[dims];
		double s = 0;
		for (int i = 0; i < dims; i++) {
			v[i] = (float) r.nextGaussian();
			s += v[i] * v[i];
		}
		float k = (float) (1 / Math.sqrt(s));
		for (int i = 0; i < dims; i++)
			v[i] *= k;
		return v;
	}
}
