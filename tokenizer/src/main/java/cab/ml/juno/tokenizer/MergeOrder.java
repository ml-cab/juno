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
package cab.ml.juno.tokenizer;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import cab.ml.juno.node.GgufReader;

/**
 * Which adjacent pair a vocabulary merges first: the pair whose joined piece has the highest score, or, where the file
 * carries no usable scores, the one that comes first in {@code tokenizer.ggml.merges}.
 *
 * <p>
 * A byte-level BPE file always ranks by the list. A SentencePiece file ranks by its scores, except when every score is
 * zero: some converters wrote them so and kept the order in the list alone. Equal scores leave nothing but the position
 * in the text to choose by, and that gives ids the model was not trained on.
 *
 * <p>
 * The list names a pair per line and often several pairs per piece. Ranks are kept per joined piece, which is what a
 * score belongs to: all lines of one piece stand together, so the list orders the pieces exactly as their scores did.
 */
final class MergeOrder {

	private final Map<String, Float> ranks;
	private final String description;

	private MergeOrder(Map<String, Float> ranks, String description) {
		this.ranks = ranks;
		this.description = description;
	}

	static MergeOrder read(GgufReader r, boolean gpt2Bpe) {
		boolean byList = gpt2Bpe || allZero((Object[]) r.meta("tokenizer.ggml.scores"));
		Map<String, Float> ranks = byList ? ranks((Object[]) r.meta("tokenizer.ggml.merges")) : Map.of();
		if (gpt2Bpe)
			return new MergeOrder(ranks, ranks.isEmpty() ? "no merges list" : "merges=" + ranks.size());
		if (!byList)
			return new MergeOrder(ranks, "merges ranked by score");
		return new MergeOrder(ranks, ranks.isEmpty() ? "merges leftmost first: every score is zero and there is no merges list"
				: "merges ranked by tokenizer.ggml.merges: every score is zero");
	}

	/** Joined piece to rank, the highest merged first; empty when the scores rank. */
	Map<String, Float> ranks() {
		return ranks;
	}

	/** How this file's merges are ranked, for the load log and {@code gguf-info}. */
	String describe() {
		return description;
	}

	private static boolean allZero(Object[] scores) {
		return scores == null || Arrays.stream(scores).allMatch(s -> ((Number) s).floatValue() == 0f);
	}

	private static Map<String, Float> ranks(Object[] merges) {
		if (merges == null)
			return Map.of();
		Map<String, Float> ranks = new HashMap<>(merges.length * 2);
		for (int i = 0; i < merges.length; i++) {
			String line = (String) merges[i];
			int space = line.indexOf(' ');
			if (space > 0 && space < line.length() - 1)
				ranks.put(line.substring(0, space) + line.substring(space + 1), (float) (merges.length - i));
		}
		return ranks;
	}
}
