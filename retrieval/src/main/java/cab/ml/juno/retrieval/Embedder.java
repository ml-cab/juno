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

/**
 * Turns text into a vector with one embedding model. Retrieval models are often trained with one prefix for queries and
 * another for documents; an implementation adds them, so a caller cannot forget or swap them.
 */
public interface Embedder {

	/** The model every vector of this embedder comes from. */
	String modelId();

	/** The vector of a search query, with the model's query prefix. */
	float[] embedQuery(String text);

	/** The vector of a passage to index, with the model's document prefix. */
	float[] embedDocument(String text);

	/** The vector of the text as given, with no prefix: for symmetric comparisons (routing, caching) and experiments. */
	float[] embedRaw(String text);
}
