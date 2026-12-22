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

/** Which rankings a {@link Retriever} builds for a query. */
public enum Mode {
	/** Vector search only. */
	VECTOR,
	/** Keyword search only. */
	KEYWORD,
	/** Vector and keyword search, fused by reciprocal rank. */
	HYBRID,
	/**
	 * {@link #HYBRID} when the query holds an identifier ({@link QueryShape#hasIdentifier}), else {@link #VECTOR}: on
	 * plain prose it gives exactly the vector result, and exact flags, fields and codes still match by keyword.
	 */
	AUTO
}
