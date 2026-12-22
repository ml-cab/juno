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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Rank fusion: combines rankings by position only, so scores of different scales never mix. */
public final class Fusion {

	private Fusion() {
	}

	/**
	 * Reciprocal rank fusion: each ranking gives the passage at rank {@code r} (from 1) the score {@code 1 / (k + r)},
	 * and the sums decide. Equal sums keep the order in which passages first appear, the first ranking first. Returns at
	 * most {@code keep} hits, carrying the fused score.
	 */
	public static List<Hit> rrf(int k, List<List<Hit>> rankings, int keep) {
		if (k < 0)
			throw new IllegalArgumentException("rrf k must be >= 0, got " + k);
		if (keep <= 0)
			throw new IllegalArgumentException("keep must be > 0, got " + keep);
		Map<String, double[]> score = new LinkedHashMap<>();
		Map<String, Passage> passage = new LinkedHashMap<>();
		for (List<Hit> ranking : rankings)
			for (int i = 0; i < ranking.size(); i++) {
				Passage p = ranking.get(i).passage();
				score.computeIfAbsent(p.id(), id -> new double[1])[0] += 1.0 / (k + i + 1);
				passage.putIfAbsent(p.id(), p);
			}
		List<String> firstSeen = new ArrayList<>(score.keySet());
		List<Hit> out = new ArrayList<>(firstSeen.size());
		for (String id : firstSeen)
			out.add(new Hit(passage.get(id), score.get(id)[0]));
		// a stable sort keeps the first-seen order among equal sums
		out.sort(Comparator.comparingDouble(Hit::score).reversed());
		return List.copyOf(out.subList(0, Math.min(keep, out.size())));
	}
}
