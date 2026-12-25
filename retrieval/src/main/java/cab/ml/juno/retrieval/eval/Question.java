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
package cab.ml.juno.retrieval.eval;

import java.util.List;

import cab.ml.juno.retrieval.Passage;

/**
 * A question with a known answer: a passage answers it when its source is one of {@code sources} and its text holds
 * {@code marker}, a phrase of the answering passage.
 */
public record Question(String text, List<String> sources, String marker) {

	public Question {
		if (text == null || text.isBlank() || marker == null || marker.isEmpty() || sources == null || sources.isEmpty())
			throw new IllegalArgumentException("a question needs its text, at least one source and a marker");
		sources = List.copyOf(sources);
	}

	public boolean answers(Passage p) {
		return sources.contains(p.source()) && p.text().contains(marker);
	}
}
