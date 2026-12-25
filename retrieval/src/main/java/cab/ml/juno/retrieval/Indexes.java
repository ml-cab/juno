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
 * The one place the concrete indexes are chosen: in memory, {@link Bm25Index} and {@link ExactVectorIndex}. A
 * deployment that keeps its indexes elsewhere replaces this class; {@link Retriever} and applications only see the
 * interfaces.
 */
public final class Indexes {

	private Indexes() {
	}

	public static KeywordIndex keyword() {
		return new Bm25Index();
	}

	public static VectorIndex vector(String modelId) {
		return new ExactVectorIndex(modelId);
	}
}
