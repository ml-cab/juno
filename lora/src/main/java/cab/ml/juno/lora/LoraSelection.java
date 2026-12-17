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
package cab.ml.juno.lora;

import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * The adapters one request asks for ({@code x_juno_loras}): names of adapters loaded with {@code --lora-serve}
 * and a scale for each. Order is kept; {@link #key()} identifies the selection for caching and for telling
 * whether a session changed its adapters.
 */
public record LoraSelection(List<Entry> entries) {

	/** One named adapter and its scale (multiplied with the scale it was served at). */
	public record Entry(String name, float scale) {
	}

	/** No adapter asked for: the request runs on the base model (plus any {@code --lora-play} overlay). */
	public static final LoraSelection NONE = new LoraSelection(List.of());

	/**
	 * @throws IllegalArgumentException for a blank or repeated name, or a scale that is not finite
	 */
	public static LoraSelection of(List<Entry> entries) {
		Set<String> seen = new HashSet<>();
		for (Entry e : entries) {
			if (e.name() == null || e.name().isBlank())
				throw new IllegalArgumentException("x_juno_loras: every entry needs a non-blank name");
			if (!seen.add(e.name()))
				throw new IllegalArgumentException("x_juno_loras names adapter '" + e.name() + "' twice");
			if (!Float.isFinite(e.scale()))
				throw new IllegalArgumentException("x_juno_loras: the scale of '" + e.name() + "' must be finite");
		}
		return entries.isEmpty() ? NONE : new LoraSelection(List.copyOf(entries));
	}

	public boolean isEmpty() {
		return entries.isEmpty();
	}

	/** {@code name:scale,...} in request order; {@code ""} for none. */
	public String key() {
		return entries.stream().map(e -> e.name() + ":" + e.scale()).collect(Collectors.joining(","));
	}
}
