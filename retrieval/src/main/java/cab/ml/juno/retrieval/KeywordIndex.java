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
 * Search by the words of a query.
 *
 * <p>Contract, for every implementation: {@link #search} returns at most {@code k} hits, score descending, equal scores
 * in insertion order; an empty index returns an empty list; {@code k <= 0} is refused. A deleted passage never appears
 * in a later result. An update is {@link #delete} then {@link #add}. Writes are not safe concurrently with searches;
 * searches between writes are safe from many threads.
 */
public interface KeywordIndex {

	/** Adds a passage; an id that is already live is refused. */
	void add(Passage passage);

	/** Deletes the live passage with this id; returns {@code false} when there is none. */
	boolean delete(String id);

	/** The {@code k} best passages for {@code query}. */
	List<Hit> search(String query, int k);

	/** Live passages. */
	int size();
}
