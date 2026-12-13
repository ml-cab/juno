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
package cab.ml.juno.node;

import java.util.List;

/** Scores query/document pairs given as token ids in the vocabulary's pair form; one score per pair. */
public interface PairScorer {

	/** The most tokens one pair may have, special tokens included. */
	int contextLength();

	/**
	 * One relevance score per pair, in order; higher means more relevant.
	 *
	 * @throws IllegalArgumentException when a pair is empty, longer than {@link #contextLength()}, or names an id
	 *                                  outside the vocabulary
	 */
	float[] score(List<int[]> pairs);
}
