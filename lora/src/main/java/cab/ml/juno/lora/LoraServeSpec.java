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

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Parses {@code --lora-serve "name=path[:scale],name=path[:scale]"}: adapters loaded unmerged and picked per
 * request by name ({@code x_juno_loras}). The scale (default 1.0) is the adapter as served; a request's scale
 * multiplies it.
 */
public final class LoraServeSpec {

	/** One served adapter. */
	public record Entry(String name, Path path, float scale) {
	}

	private LoraServeSpec() {
	}

	/** @throws IllegalArgumentException naming {@code --lora-serve} for an entry without a name, or a repeated one */
	public static List<Entry> parse(String raw) {
		if (raw == null || raw.isBlank())
			throw new IllegalArgumentException("--lora-serve needs name=path[:scale] entries");
		List<Entry> out = new ArrayList<>();
		Set<String> names = new HashSet<>();
		for (String part : raw.split(",")) {
			String s = part.strip();
			int eq = s.indexOf('=');
			if (eq <= 0 || eq == s.length() - 1)
				throw new IllegalArgumentException("--lora-serve entries are name=path[:scale] (got '" + s + "')");
			String name = s.substring(0, eq).strip();
			LoraPlaySpec.Entry play = LoraPlaySpec.parse(s.substring(eq + 1).strip()).get(0);
			if (!names.add(name))
				throw new IllegalArgumentException("--lora-serve names adapter '" + name + "' twice");
			out.add(new Entry(name, play.path(), play.scale()));
		}
		return List.copyOf(out);
	}
}
