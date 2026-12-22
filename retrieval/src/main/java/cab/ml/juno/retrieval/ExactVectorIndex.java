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
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

/**
 * Exact vector search in memory: the dot product of the query with every stored vector (cosine, for the unit vectors
 * an embedding model returns), the best {@code k} kept in a bounded heap. {@link #delete} swaps the last row into the
 * deleted one and frees it at once; each row keeps the sequence number of its {@code add}, so equal scores still come
 * back in insertion order.
 */
public final class ExactVectorIndex implements VectorIndex {

	private final String modelId;
	private final List<float[]> vectors = new ArrayList<>();
	private final List<Passage> passages = new ArrayList<>();
	private final List<Long> sequence = new ArrayList<>();
	private final Map<String, Integer> row = new HashMap<>();
	private long nextSequence;
	private int dimensions = -1;

	public ExactVectorIndex(String modelId) {
		if (modelId == null || modelId.isBlank())
			throw new IllegalArgumentException("an index needs the id of its embedding model");
		this.modelId = modelId;
	}

	@Override
	public String modelId() {
		return modelId;
	}

	@Override
	public void add(Passage passage, float[] vector) {
		if (dimensions >= 0 && vector.length != dimensions)
			throw new IllegalArgumentException("vector of " + vector.length + " values; the index holds " + dimensions);
		if (row.containsKey(passage.id()))
			throw new IllegalArgumentException("passage " + passage.id() + " is already in the index");
		dimensions = vector.length;
		row.put(passage.id(), vectors.size());
		vectors.add(vector);
		passages.add(passage);
		sequence.add(nextSequence++);
	}

	@Override
	public boolean delete(String id) {
		Integer r = row.remove(id);
		if (r == null)
			return false;
		int last = vectors.size() - 1;
		if (r != last) {
			vectors.set(r, vectors.get(last));
			passages.set(r, passages.get(last));
			sequence.set(r, sequence.get(last));
			row.put(passages.get(r).id(), r);
		}
		vectors.remove(last);
		passages.remove(last);
		sequence.remove(last);
		return true;
	}

	@Override
	public List<Hit> search(String queryModelId, float[] query, int k) {
		if (k <= 0)
			throw new IllegalArgumentException("k must be > 0, got " + k);
		if (!modelId.equals(queryModelId))
			throw new IllegalArgumentException(
					"the index was made with " + modelId + ", the query with " + queryModelId);
		if (vectors.isEmpty())
			return List.of();
		if (query.length != dimensions)
			throw new IllegalArgumentException("query of " + query.length + " values; the index holds " + dimensions);
		int n = vectors.size();
		double[] score = new double[n];
		for (int i = 0; i < n; i++) {
			float[] v = vectors.get(i);
			double s = 0;
			for (int d = 0; d < v.length; d++)
				s += v[d] * query[d];
			score[i] = s;
		}
		PriorityQueue<Integer> heap = new PriorityQueue<>(k + 1, (a, b) -> score[a] != score[b]
				? Double.compare(score[a], score[b])
				: Long.compare(sequence.get(b), sequence.get(a)));
		for (int i = 0; i < n; i++) {
			heap.add(i);
			if (heap.size() > k)
				heap.poll();
		}
		Hit[] out = new Hit[heap.size()];
		for (int i = out.length - 1; i >= 0; i--) {
			int r = heap.poll();
			out[i] = new Hit(passages.get(r), score[r]);
		}
		return List.of(out);
	}

	@Override
	public int size() {
		return vectors.size();
	}
}
