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
package cab.ml.juno.node;

import java.util.concurrent.ConcurrentHashMap;

import cab.ml.juno.lora.LoraSelection;

/**
 * The adapters each request in flight asked for ({@code x_juno_loras}), by the key its forward passes carry
 * (the session id, else the request id). The coordinator sets an entry before a request's first forward pass and
 * clears it when the request's KV goes; a cluster node sets it from the forward request it receives. A key with
 * no entry runs with {@link LoraSelection#NONE}. One registry per process: in local mode the coordinator and the
 * handlers share it.
 */
public final class LoraRequestSelections {

	private static final LoraRequestSelections SHARED = new LoraRequestSelections();

	private final ConcurrentHashMap<String, LoraSelection> byKey = new ConcurrentHashMap<>();
	private volatile java.util.List<String> served = java.util.List.of();

	/** The adapter names this process serves per request ({@code --lora-serve}), for request validation. */
	public void serve(java.util.List<String> names) {
		served = java.util.List.copyOf(names);
	}

	public java.util.List<String> served() {
		return served;
	}

	public static LoraRequestSelections shared() {
		return SHARED;
	}

	/** @return the selection {@code key} had before (NONE when it had none) */
	public LoraSelection set(String key, LoraSelection selection) {
		LoraSelection prev = selection.isEmpty() ? byKey.remove(key) : byKey.put(key, selection);
		return prev == null ? LoraSelection.NONE : prev;
	}

	public LoraSelection get(String key) {
		return byKey.getOrDefault(key, LoraSelection.NONE);
	}

	public void clear(String key) {
		byKey.remove(key);
	}
}
