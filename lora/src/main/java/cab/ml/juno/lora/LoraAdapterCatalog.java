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

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The adapters a process serves per request: the {@code --lora-play} overlay (applied to every request, may be
 * absent) and the named {@code --lora-serve} adapters. {@link #resolve} turns a request's selection into the one
 * adapter set its forward pass applies, rank-concatenated by {@link LoraPlaybackMerge} (so one adapter at scale
 * 1.0 without an overlay is that adapter's own set, the same object {@code --lora-play} would play), and caches
 * it: each distinct selection is merged once. The cache is bounded; the least recently used selection goes
 * first.
 */
public final class LoraAdapterCatalog {

	static final int CACHE_SELECTIONS = 64;

	private final LoraAdapterSet overlay;
	private final Map<String, LoraPlaybackMerge.ScaledAdapterSet> served;
	private final Map<String, LoraAdapterSet> cache = Collections
			.synchronizedMap(new LinkedHashMap<>(16, 0.75f, true) {
				@Override
				protected boolean removeEldestEntry(Map.Entry<String, LoraAdapterSet> e) {
					return size() > CACHE_SELECTIONS;
				}
			});

	private LoraAdapterCatalog(LoraAdapterSet overlay, Map<String, LoraPlaybackMerge.ScaledAdapterSet> served) {
		this.overlay = overlay;
		this.served = served;
	}

	/**
	 * @param overlay  the {@code --lora-play} set applied to every request, or null
	 * @param serveRaw the {@code --lora-serve} value
	 * @throws IllegalArgumentException for a QA-LoRA or DoRA adapter: they are served only through {@code
	 *                                  --lora-play}, alone at scale 1.0
	 */
	public static LoraAdapterCatalog load(LoraAdapterSet overlay, String serveRaw) throws IOException {
		Map<String, LoraPlaybackMerge.ScaledAdapterSet> served = new LinkedHashMap<>();
		for (LoraServeSpec.Entry e : LoraServeSpec.parse(serveRaw)) {
			LoraAdapterSet set = LoraAdapterSet.load(e.path());
			if (!set.allQa().isEmpty() || !set.magnitudes().isEmpty())
				throw new IllegalArgumentException("--lora-serve " + e.name() + "=" + e.path()
						+ " is a QA-LoRA or DoRA adapter; those play only alone at scale 1.0 with --lora-play");
			served.put(e.name(), new LoraPlaybackMerge.ScaledAdapterSet(set, e.scale(), e.name()));
		}
		return new LoraAdapterCatalog(overlay, served);
	}

	/** The served names, in {@code --lora-serve} order. */
	public List<String> names() {
		return List.copyOf(served.keySet());
	}

	/** @throws IllegalArgumentException naming the first unknown adapter and the served ones */
	public void validate(LoraSelection selection) {
		for (LoraSelection.Entry e : selection.entries())
			if (!served.containsKey(e.name()))
				throw new IllegalArgumentException("x_juno_loras names adapter '" + e.name()
						+ "', which this server does not serve; served: " + names());
	}

	/** The adapter set a request with {@code selection} runs with. */
	public LoraAdapterSet resolve(LoraSelection selection) {
		if (selection.isEmpty())
			return overlay != null ? overlay : LoraAdapterSet.none();
		LoraAdapterSet hit = cache.get(selection.key());
		if (hit != null)
			return hit;
		validate(selection);
		List<LoraPlaybackMerge.ScaledAdapterSet> sets = new ArrayList<>();
		if (overlay != null)
			sets.add(new LoraPlaybackMerge.ScaledAdapterSet(overlay, 1.0f, "--lora-play"));
		for (LoraSelection.Entry e : selection.entries()) {
			LoraPlaybackMerge.ScaledAdapterSet s = served.get(e.name());
			sets.add(new LoraPlaybackMerge.ScaledAdapterSet(s.adapters(), s.scale() * e.scale(), e.name()));
		}
		LoraAdapterSet merged = LoraPlaybackMerge.merge(sets);
		cache.put(selection.key(), merged);
		return merged;
	}
}
