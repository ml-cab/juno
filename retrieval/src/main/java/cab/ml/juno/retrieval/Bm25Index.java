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

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

/**
 * Keyword search by BM25 ({@code k1 = 1.2}, {@code b = 0.75}, {@code idf = ln(1 + (N - df + 0.5) / (df + 0.5))}) over
 * the tokens of {@link Tokens}, in memory. A query's distinct tokens are scored.
 *
 * <p>{@link #delete} marks the passage dead: it is skipped at search at once, while the collection statistics
 * ({@code N}, {@code df}, average length) still count it until {@link #compact()} rebuilds them, after which the
 * scores equal those of a fresh index of the live passages.
 */
public final class Bm25Index implements KeywordIndex {

	public static final double K1 = 1.2;
	public static final double B = 0.75;

	private final List<Passage> passages = new ArrayList<>();
	private final List<Integer> lengths = new ArrayList<>();
	private final Map<String, Integer> liveDoc = new HashMap<>();
	private final Map<String, Postings> postings = new HashMap<>();
	private final BitSet dead = new BitSet();
	private long totalLength;

	private static final class Postings {
		int[] docs = new int[4];
		int[] tfs = new int[4];
		int size;

		void add(int doc, int tf) {
			if (size == docs.length) {
				docs = java.util.Arrays.copyOf(docs, size * 2);
				tfs = java.util.Arrays.copyOf(tfs, size * 2);
			}
			docs[size] = doc;
			tfs[size++] = tf;
		}
	}

	@Override
	public void add(Passage passage) {
		if (liveDoc.containsKey(passage.id()))
			throw new IllegalArgumentException("passage " + passage.id() + " is already in the index");
		int doc = passages.size();
		List<String> tokens = Tokens.of(passage.text());
		Map<String, Integer> tf = new HashMap<>();
		for (String t : tokens)
			tf.merge(t, 1, Integer::sum);
		// insertion order of terms does not affect scores; postings stay in document order
		for (Map.Entry<String, Integer> e : tf.entrySet())
			postings.computeIfAbsent(e.getKey(), t -> new Postings()).add(doc, e.getValue());
		passages.add(passage);
		lengths.add(tokens.size());
		totalLength += tokens.size();
		liveDoc.put(passage.id(), doc);
	}

	@Override
	public boolean delete(String id) {
		Integer doc = liveDoc.remove(id);
		if (doc == null)
			return false;
		dead.set(doc);
		return true;
	}

	/** Rebuilds the postings and statistics from the live passages, in their insertion order. */
	public void compact() {
		List<Passage> live = new ArrayList<>(liveDoc.size());
		for (int doc = 0; doc < passages.size(); doc++)
			if (!dead.get(doc))
				live.add(passages.get(doc));
		passages.clear();
		lengths.clear();
		liveDoc.clear();
		postings.clear();
		dead.clear();
		totalLength = 0;
		for (Passage p : live)
			add(p);
	}

	@Override
	public List<Hit> search(String query, int k) {
		if (k <= 0)
			throw new IllegalArgumentException("k must be > 0, got " + k);
		int n = passages.size();
		if (liveDoc.isEmpty())
			return List.of();
		double avgLength = (double) totalLength / n;
		double[] score = new double[n];
		BitSet touched = new BitSet(n);
		for (String term : new LinkedHashSet<>(Tokens.of(query))) {
			Postings p = postings.get(term);
			if (p == null)
				continue;
			double idf = Math.log(1 + (n - p.size + 0.5) / (p.size + 0.5));
			for (int i = 0; i < p.size; i++) {
				int doc = p.docs[i];
				double tf = p.tfs[i];
				score[doc] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths.get(doc) / avgLength));
				touched.set(doc);
			}
		}
		// min-heap of the best k: lower score first, and among equal scores the later document first
		PriorityQueue<Integer> heap = new PriorityQueue<>(k + 1,
				(a, b) -> score[a] != score[b] ? Double.compare(score[a], score[b]) : Integer.compare(b, a));
		for (int doc = touched.nextSetBit(0); doc >= 0; doc = touched.nextSetBit(doc + 1)) {
			if (dead.get(doc))
				continue;
			heap.add(doc);
			if (heap.size() > k)
				heap.poll();
		}
		Hit[] out = new Hit[heap.size()];
		for (int i = out.length - 1; i >= 0; i--) {
			int doc = heap.poll();
			out[i] = new Hit(passages.get(doc), score[doc]);
		}
		return List.of(out);
	}

	@Override
	public int size() {
		return liveDoc.size();
	}
}
