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

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import com.fasterxml.jackson.databind.JsonNode;

import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Pure mapping helpers between Juno internals and the OpenAI wire format.
 */
public final class OpenAiAdapter {

	private OpenAiAdapter() {
	}

	/**
	 * Maps OpenAI {@code frequency_penalty} (−2..2) to Juno
	 * {@code repetitionPenalty} (≥ 1).
	 */
	public static float repetitionPenaltyFromFrequencyPenalty(float frequencyPenalty) {
		float positive = Math.max(0f, frequencyPenalty / 2.0f);
		return 1.0f + positive;
	}

	/**
	 * Checks {@code n}, the number of choices: absent or 1 always passes; above
	 * 1 it must not exceed {@code --max-choices} and cannot be combined with a
	 * session, which holds one KV history.
	 *
	 * @return {@code null} when allowed; otherwise the error message for a 400
	 */
	public static String validateCompletionsN(Integer n, int maxChoices, boolean withSession) {
		if (n == null || n == 1)
			return null;
		if (n < 1)
			return "n must be >= 1 (got " + n + ")";
		if (maxChoices <= 1)
			return "n above 1 is turned off on this server (--max-choices 1); got n=" + n;
		if (n > maxChoices)
			return "n must be at most " + maxChoices + " on this server (--max-choices); got n=" + n;
		if (withSession)
			return "n above 1 cannot be combined with x_juno_session_id: a session holds one conversation history";
		return null;
	}

	/**
	 * Shape-check {@code response_format}. Absent or {@code type=text|json_object|json_schema}
	 * is accepted; other types fail closed.
	 *
	 * @return error message, or {@code null} when allowed
	 */
	public static String validateResponseFormat(JsonNode responseFormat) {
		return OpenAiResponseFormat.validate(responseFormat);
	}

	/**
	 * Parse OpenAI {@code stop} (string or array of strings, max 4).
	 *
	 * @return stop strings, or empty when absent
	 * @throws IllegalArgumentException when the shape is invalid
	 */
	public static String[] parseStop(JsonNode stop) {
		if (stop == null || stop.isNull() || stop.isMissingNode())
			return new String[0];
		if (stop.isTextual()) {
			String s = stop.asText();
			return s.isBlank() ? new String[0] : new String[] { s };
		}
		if (!stop.isArray())
			throw new IllegalArgumentException("stop must be a string or array of strings");
		if (stop.size() > 4)
			throw new IllegalArgumentException("stop array may contain at most 4 strings");
		List<String> out = new ArrayList<>(stop.size());
		for (JsonNode n : stop) {
			if (n == null || !n.isTextual())
				throw new IllegalArgumentException("stop array entries must be strings");
			String s = n.asText();
			if (!s.isBlank())
				out.add(s);
		}
		return out.toArray(String[]::new);
	}

	/**
	 * Tokenize stop strings; single-token encodings become stop token ids for
	 * early halt. Multi-token stops rely on decoded-text matching.
	 */
	public static int[] stopTokenIdsFromStrings(Tokenizer tokenizer, String[] stopStrings, int[] existing) {
		Set<Integer> ids = new LinkedHashSet<>();
		if (existing != null) {
			for (int id : existing)
				ids.add(id);
		}
		if (tokenizer != null && stopStrings != null) {
			for (String s : stopStrings) {
				if (s == null || s.isBlank())
					continue;
				int[] encoded = tokenizer.encode(s);
				if (encoded != null && encoded.length == 1)
					ids.add(encoded[0]);
			}
		}
		return ids.stream().mapToInt(Integer::intValue).toArray();
	}

	/** Union of two stop-token-id sets, order-preserving and duplicate-free. */
	public static int[] mergeStopTokenIds(int[] existing, int[] extra) {
		if (extra == null || extra.length == 0)
			return existing == null ? new int[0] : existing;
		Set<Integer> ids = new LinkedHashSet<>();
		if (existing != null) {
			for (int id : existing)
				ids.add(id);
		}
		for (int id : extra)
			ids.add(id);
		return ids.stream().mapToInt(Integer::intValue).toArray();
	}

	public static String toOpenAiFinishReason(GenerationResult.StopReason reason) {
		return switch (reason) {
		case EOS_TOKEN, STOP_TOKEN -> "stop";
		case MAX_TOKENS -> "length";
		case ERROR -> "error";
		case CANCELLED -> "cancelled";
		};
	}

	/**
	 * OpenAI-style completion id: {@code chatcmpl-} + request UUID without hyphens.
	 */
	public static String chatCompletionId(String requestId) {
		String compact = requestId.replace("-", "");
		return "chatcmpl-" + compact;
	}
}
