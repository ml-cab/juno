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
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.RerankModel;

/**
 * A {@link Reranker} over a {@link JunoPlayer} that holds a reranker model. A reranker reads the query and a passage
 * together, so its input limit counts both: a passage that fits the embedding model can still be refused here, and is
 * then named by its id.
 */
public final class PlayerReranker implements Reranker {

	private static final Pattern DOCUMENT = Pattern.compile("document (\\d+)");

	private final JunoPlayer player;

	private PlayerReranker(JunoPlayer player) {
		if (!player.isReranker())
			throw new IllegalArgumentException(player.modelId() + " is not a reranker");
		this.player = player;
	}

	public static PlayerReranker of(JunoPlayer player) {
		return new PlayerReranker(player);
	}

	@Override
	public List<Hit> rerank(String query, List<Hit> candidates) {
		List<RerankModel.Ranked> ranked;
		try {
			ranked = player.rerank(query, candidates.stream().map(h -> h.passage().text()).toList());
		} catch (IllegalArgumentException e) {
			Matcher m = DOCUMENT.matcher(String.valueOf(e.getMessage()));
			if (m.find()) {
				int i = Integer.parseInt(m.group(1));
				if (i >= 0 && i < candidates.size())
					throw new IllegalArgumentException("passage " + candidates.get(i).passage().id() + " was refused by "
							+ player.modelId() + ": " + e.getMessage(), e);
			}
			throw e;
		}
		List<Hit> out = new ArrayList<>(ranked.size());
		for (RerankModel.Ranked r : ranked)
			out.add(new Hit(candidates.get(r.index()).passage(), r.score()));
		return out;
	}
}
