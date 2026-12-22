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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

import cab.ml.juno.retrieval.Passage;

/**
 * Fits passages to a model's input: a passage the check refuses (an {@link IllegalArgumentException}, as Juno throws
 * for an input over a model's length) is split in two by words, again until every part fits; parts get ids {@code ~1},
 * {@code ~2}. Run it with the strictest model, so every model in an evaluation sees the same passages.
 */
public final class Fitting {

	/** The fitted passages and the counts before and after. */
	public record Result(List<Passage> passages, int before, int after) {
	}

	private Fitting() {
	}

	public static Result fit(List<Passage> corpus, Consumer<String> check) {
		List<Passage> out = new ArrayList<>(corpus.size());
		for (Passage p : corpus)
			fitOne(check, p, out);
		return new Result(List.copyOf(out), corpus.size(), out.size());
	}

	private static void fitOne(Consumer<String> check, Passage p, List<Passage> out) {
		try {
			check.accept(p.text());
			out.add(p);
		} catch (IllegalArgumentException tooLong) {
			String[] w = p.text().split("\\s+");
			if (w.length < 2)
				throw tooLong;
			int half = w.length / 2;
			fitOne(check, new Passage(p.id() + "~1", p.source(), String.join(" ", Arrays.copyOfRange(w, 0, half))), out);
			fitOne(check, new Passage(p.id() + "~2", p.source(), String.join(" ", Arrays.copyOfRange(w, half, w.length))),
					out);
		}
	}
}
