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

import java.util.Objects;

/**
 * The unit that is indexed and returned: an id unique within an index, the source it came from (a file name, a URL),
 * and its text.
 */
public record Passage(String id, String source, String text) {

	public Passage {
		Objects.requireNonNull(id, "id");
		Objects.requireNonNull(text, "text");
		source = source == null ? "" : source;
	}
}
