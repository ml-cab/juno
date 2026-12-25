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

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.models.SupportedModel;

/**
 * An {@link Embedder} over a {@link JunoPlayer}. Juno adds no query or document prefixes itself; {@link #of} takes
 * them from the model store entry, so they are always right for the model.
 */
public final class PlayerEmbedder implements Embedder {

	private final JunoPlayer player;
	private final String queryPrefix;
	private final String documentPrefix;

	private PlayerEmbedder(JunoPlayer player, String queryPrefix, String documentPrefix) {
		if (player.isReranker())
			throw new IllegalArgumentException(player.modelId() + " is a reranker: it produces no embeddings");
		this.player = player;
		this.queryPrefix = queryPrefix;
		this.documentPrefix = documentPrefix;
	}

	/** The player of a model store entry, with the entry's query and document prefixes. */
	public static PlayerEmbedder of(SupportedModel entry, JunoPlayer player) {
		return new PlayerEmbedder(player, entry.queryPrefix(), entry.documentPrefix());
	}

	/** A player with prefixes given by the caller, for a model outside the store. */
	public static PlayerEmbedder withPrefixes(JunoPlayer player, String queryPrefix, String documentPrefix) {
		return new PlayerEmbedder(player, queryPrefix, documentPrefix);
	}

	/** A player with no prefixes: every method embeds the text as given. */
	public static PlayerEmbedder raw(JunoPlayer player) {
		return new PlayerEmbedder(player, null, null);
	}

	static String prefixed(String prefix, String text) {
		return prefix == null || prefix.isEmpty() ? text : prefix + text;
	}

	@Override
	public String modelId() {
		return player.modelId();
	}

	@Override
	public float[] embedQuery(String text) {
		return player.embed(prefixed(queryPrefix, text));
	}

	@Override
	public float[] embedDocument(String text) {
		return player.embed(prefixed(documentPrefix, text));
	}

	@Override
	public float[] embedRaw(String text) {
		return player.embed(text);
	}
}
