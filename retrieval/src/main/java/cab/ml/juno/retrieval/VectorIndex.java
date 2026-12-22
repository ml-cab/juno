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

/**
 * Search by an embedding vector. Every vector of an index comes from one embedding model, named by {@link #modelId()}:
 * vectors of different models do not compare, so a query of another model is refused.
 *
 * <p>Contract, for every implementation: {@link #search} returns at most {@code k} hits, score descending, equal scores
 * in insertion order; an empty index returns an empty list; {@code k <= 0} is refused, and so is a vector of another
 * dimension or a query of another model. A deleted passage never appears in a later result. An update is
 * {@link #delete} then {@link #add}. Writes are not safe concurrently with searches; searches between writes are safe
 * from many threads.
 */
public interface VectorIndex {

	/** The embedding model every vector of this index comes from. */
	String modelId();

	/** Adds a passage with its vector (a unit vector, as {@code JunoPlayer.embed} returns); a live id is refused. */
	void add(Passage passage, float[] vector);

	/** Deletes the live passage with this id; returns {@code false} when there is none. */
	boolean delete(String id);

	/** The {@code k} passages nearest to {@code query}, a vector of {@code queryModelId}. */
	List<Hit> search(String queryModelId, float[] query, int k);

	/** Live passages. */
	int size();
}
