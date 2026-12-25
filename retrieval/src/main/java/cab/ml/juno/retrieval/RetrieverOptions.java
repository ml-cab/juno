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

import java.util.Objects;

/**
 * Settings of a {@link Retriever}: how many candidates each ranking contributes, how many hits a search returns, the
 * reciprocal rank fusion constant, and the {@link Mode}.
 */
public record RetrieverOptions(int candidates, int keep, int rrfK, Mode mode) {

	public RetrieverOptions {
		if (keep < 1)
			throw new IllegalArgumentException("keep must be >= 1, got " + keep);
		if (candidates < keep)
			throw new IllegalArgumentException("candidates (" + candidates + ") must be >= keep (" + keep + ")");
		if (rrfK < 0)
			throw new IllegalArgumentException("rrfK must be >= 0, got " + rrfK);
		Objects.requireNonNull(mode, "mode");
	}

	/** 20 candidates, 5 kept, fusion constant 60, {@link Mode#AUTO}. */
	public static RetrieverOptions defaults() {
		return new RetrieverOptions(20, 5, 60, Mode.AUTO);
	}

	public RetrieverOptions withMode(Mode m) {
		return new RetrieverOptions(candidates, keep, rrfK, m);
	}

	public RetrieverOptions withKeep(int k) {
		return new RetrieverOptions(candidates, k, rrfK, mode);
	}

	public RetrieverOptions withCandidates(int c) {
		return new RetrieverOptions(c, keep, rrfK, mode);
	}

	public RetrieverOptions withRrfK(int k) {
		return new RetrieverOptions(candidates, keep, k, mode);
	}
}
