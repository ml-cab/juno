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
package cab.ml.juno.coordinator;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;

import cab.ml.juno.sampler.LogitBias;

/**
 * Parses and checks a request's token bias: a JSON object from token id (as a
 * string key, the OpenAI wire shape) to a number in [-100, 100].
 *
 * <p>Every shape the sampler could not honour is refused here, before a
 * request is queued: a non-object, a key that is not a non-negative integer, an
 * id at or above the model's vocabulary size, a value outside [-100, 100], more
 * entries than {@code --max-bias-entries}, or any entry when that limit is 0.
 */
public final class LogitBiasField {

	/** The request's bias is malformed or over a limit; answer HTTP 400. */
	public static final class InvalidLogitBiasException extends IllegalArgumentException {
		private static final long serialVersionUID = 1L;

		InvalidLogitBiasException(String message) {
			super(message);
		}
	}

	private LogitBiasField() {
	}

	/** As {@link #parse(JsonNode, int, int, String)} with the OpenAI field name. */
	public static LogitBias parse(JsonNode node, int maxEntries, int vocabSize) {
		return parse(node, maxEntries, vocabSize, "logit_bias");
	}

	/**
	 * @param node       the field; null, JSON null or missing gives
	 *                   {@link LogitBias#NONE}
	 * @param maxEntries {@code --max-bias-entries}; 0 refuses any entry
	 * @param vocabSize  the model's vocabulary size; ids must be below it
	 * @param field      the field name used in error messages
	 * @throws InvalidLogitBiasException naming {@code field}
	 */
	public static LogitBias parse(JsonNode node, int maxEntries, int vocabSize, String field) {
		if (node == null || node.isNull() || node.isMissingNode())
			return LogitBias.NONE;
		if (!node.isObject())
			throw new InvalidLogitBiasException(field + " must be an object mapping token ids to numbers");
		int size = node.size();
		if (size == 0)
			return LogitBias.NONE;
		if (maxEntries == 0)
			throw new InvalidLogitBiasException(
					field + " is turned off on this server (--max-bias-entries 0)");
		if (size > maxEntries)
			throw new InvalidLogitBiasException(field + " has " + size + " entries; this server accepts at most "
					+ maxEntries + " (--max-bias-entries)");
		Map<Integer, Float> bias = new HashMap<>(size * 2);
		Iterator<Map.Entry<String, JsonNode>> it = node.fields();
		while (it.hasNext()) {
			Map.Entry<String, JsonNode> e = it.next();
			int id = tokenId(e.getKey(), field);
			if (id >= vocabSize)
				throw new InvalidLogitBiasException(field + " token id " + id
						+ " is outside the model's vocabulary (size " + vocabSize + ")");
			JsonNode v = e.getValue();
			if (v == null || !v.isNumber())
				throw new InvalidLogitBiasException(field + " value for token id " + id + " must be a number");
			double d = v.asDouble();
			if (!(d >= LogitBias.MIN && d <= LogitBias.MAX))
				throw new InvalidLogitBiasException(
						field + " value for token id " + id + " must be -100..100, got: " + v.asText());
			bias.put(id, (float) d);
		}
		return LogitBias.of(bias);
	}

	private static int tokenId(String key, String field) {
		try {
			int id = Integer.parseInt(key.strip());
			if (id >= 0)
				return id;
		} catch (NumberFormatException ignored) {
		}
		throw new InvalidLogitBiasException(field + " keys must be non-negative integer token ids, got: \"" + key + "\"");
	}
}
