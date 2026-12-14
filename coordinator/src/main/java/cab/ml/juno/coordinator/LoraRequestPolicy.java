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
import java.util.List;

import com.fasterxml.jackson.databind.JsonNode;

import cab.ml.juno.lora.LoraSelection;

/**
 * {@code x_juno_loras}: the LoRA adapters one request runs with, picked by name from those the server was started
 * with ({@code --lora-serve}). The field is a list of {@code {"name": string, "scale": number}} objects
 * ({@code scale} defaults to 1.0); absent, {@code null} or {@code []} means none. A request naming an adapter the
 * server does not serve, or any selection on a server without {@code --lora-serve}, is refused before it is
 * scheduled.
 */
public final class LoraRequestPolicy {

	private LoraRequestPolicy() {
	}

	/** @throws IllegalArgumentException naming {@code x_juno_loras} when the value has another shape */
	public static LoraSelection parse(JsonNode node) {
		if (node == null || node.isNull() || node.isMissingNode())
			return LoraSelection.NONE;
		if (!node.isArray())
			throw new IllegalArgumentException(
					"x_juno_loras must be a list of {\"name\": string, \"scale\": number} objects");
		List<LoraSelection.Entry> entries = new ArrayList<>();
		for (JsonNode e : node) {
			if (!e.isObject() || !e.path("name").isTextual())
				throw new IllegalArgumentException(
						"x_juno_loras entries are {\"name\": string, \"scale\": number} objects (got " + e + ")");
			JsonNode scale = e.get("scale");
			if (scale != null && !scale.isNull() && !scale.isNumber())
				throw new IllegalArgumentException("x_juno_loras: the scale of '" + e.path("name").asText()
						+ "' must be a number");
			entries.add(new LoraSelection.Entry(e.path("name").asText(),
					scale == null || scale.isNull() ? 1.0f : (float) scale.asDouble()));
		}
		return LoraSelection.of(entries);
	}

	/**
	 * @param served the adapter names the server was started with ({@code --lora-serve}); empty for none
	 * @throws IllegalArgumentException naming the adapter, or {@code --lora-serve} when the server serves none
	 */
	public static void check(LoraSelection selection, List<String> served) {
		if (selection.isEmpty())
			return;
		if (served.isEmpty())
			throw new IllegalArgumentException("x_juno_loras picks adapters per request, but this server serves none: "
					+ "start it with --lora-serve name=path,... (--lora-play applies to every request)");
		for (LoraSelection.Entry e : selection.entries())
			if (!served.contains(e.name()))
				throw new IllegalArgumentException("x_juno_loras names adapter '" + e.name()
						+ "', which this server does not serve; served: " + served);
	}
}
