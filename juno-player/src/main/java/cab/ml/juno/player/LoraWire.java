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
package cab.ml.juno.player;

import java.util.List;

import cab.ml.juno.api.grpc.LoraChoice;
import cab.ml.juno.lora.LoraSelection;
import cab.ml.juno.node.LoraRequestSelections;

/** The adapters a request runs with ({@code x_juno_loras}), as the cluster forward request carries them. */
final class LoraWire {

	private LoraWire() {
	}

	/** The selection registered for {@code key} (session id, else request id), for every pass to every node. */
	static List<LoraChoice> forKey(String key) {
		LoraSelection s = LoraRequestSelections.shared().get(key);
		if (s.isEmpty())
			return List.of();
		return s.entries().stream()
				.map(e -> LoraChoice.newBuilder().setName(e.name()).setScale(e.scale()).build()).toList();
	}
}
