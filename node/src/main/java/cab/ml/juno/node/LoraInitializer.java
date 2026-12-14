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

import java.util.Collection;
import java.util.List;
import java.util.Random;

import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterConfig;
import cab.ml.juno.lora.LoraAdapterSet;

/**
 * Creates LoRA adapters in stable layer/projection order and validates loaded
 * checkpoints against model dimensions via {@link LoraModelLayout}.
 */
public final class LoraInitializer {

	private LoraInitializer() {
	}

	/**
	 * Create adapters for every layer and every projection in {@code targets},
	 * ordered by increasing layer index then {@link LoraProjection} enum order.
	 * Uses legacy-normal standard LoRA (compatibility overload).
	 */
	public static LoraAdapterSet create(LlamaConfig cfg, Collection<LoraProjection> targets, int rank, float alpha,
			Random rng) {
		return create(cfg, targets, LoraAdapterConfig.legacy(rank, alpha), rng);
	}

	/** Create adapters from explicit {@link LoraAdapterConfig}. */
	public static LoraAdapterSet create(LlamaConfig cfg, Collection<LoraProjection> targets, LoraAdapterConfig config,
			Random rng) {
		return create(LoraModelLayout.forArchitecture(cfg.architecture(), cfg), targets, config, rng);
	}

	/** Create adapters using an explicit architecture layout. */
	public static LoraAdapterSet create(LoraModelLayout layout, Collection<LoraProjection> targets,
			LoraAdapterConfig config, Random rng) {
		List<LoraProjection> ordered = LoraProjection.sortedUnique(targets);
		if (ordered.isEmpty())
			throw new IllegalArgumentException("targets must not be empty");
		if (config.mode() == cab.ml.juno.lora.LoraMode.DORA)
			throw new IllegalArgumentException("DoRA requires DoraInitializer.create (needs GGUF tensors)");
		if (config.mode() == cab.ml.juno.lora.LoraMode.QA_LORA)
			throw new IllegalArgumentException("QA-LoRA requires QaLoraInitializer.create (needs GGUF tensors)");

		LoraAdapterSet set = new LoraAdapterSet();
		for (int li = 0; li < layout.numLayers(); li++) {
			for (LoraProjection proj : ordered) {
				LoraProjectionBinding b = layout.binding(li, proj);
				set.add(li, proj.key(), new LoraAdapter(config, b.inDim(), b.outDim(), rng));
			}
		}
		return set;
	}

	/** Convenience: parse target spec then {@link #create}. */
	public static LoraAdapterSet create(LlamaConfig cfg, String targetSpec, int rank, float alpha, Random rng) {
		return create(cfg, LoraProjection.parseTargets(targetSpec), rank, alpha, rng);
	}

	/**
	 * Validate that every adapter key, layer, and shape matches {@code cfg}.
	 *
	 * @throws IllegalArgumentException on mismatch or unknown projection
	 */
	public static void validate(LoraAdapterSet adapters, LlamaConfig cfg) {
		validate(adapters, LoraModelLayout.forArchitecture(cfg.architecture(), cfg));
	}

	/** Validate against an explicit layout (required for Qwen3 {@code qDim} shapes). */
	public static void validate(LoraAdapterSet adapters, LoraModelLayout layout) {
		if (adapters == LoraAdapterSet.none())
			return;
		if (adapters == null || adapters.size() == 0)
			throw new IllegalArgumentException("adapter set is empty");

		for (var entry : adapters.asMap().entrySet()) {
			String key = entry.getKey();
			int layer;
			String projKey;
			try {
				layer = LoraAdapterSet.keyLayer(key);
				projKey = LoraAdapterSet.keyProj(key);
			} catch (RuntimeException e) {
				throw new IllegalArgumentException("invalid adapter key: " + key, e);
			}
			if (layer < 0 || layer >= layout.numLayers())
				throw new IllegalArgumentException(
						"adapter layer " + layer + " out of range [0," + layout.numLayers() + ")");

			LoraProjection proj = LoraProjection.fromKey(projKey);
			LoraAdapter a = entry.getValue();
			LoraProjectionBinding b = layout.binding(layer, proj);
			if (a.inDim != b.inDim() || a.outDim != b.outDim())
				throw new IllegalArgumentException("adapter " + key + " shape " + a.outDim + "×" + a.inDim
						+ " does not match model " + b.outDim() + "×" + b.inDim());
		}
		for (var entry : adapters.asQaMap().entrySet()) {
			String key = entry.getKey();
			int layer = LoraAdapterSet.keyLayer(key);
			String projKey = LoraAdapterSet.keyProj(key);
			if (layer < 0 || layer >= layout.numLayers())
				throw new IllegalArgumentException(
						"QA adapter layer " + layer + " out of range [0," + layout.numLayers() + ")");
			LoraProjection proj = LoraProjection.fromKey(projKey);
			var a = entry.getValue();
			LoraProjectionBinding b = layout.binding(layer, proj);
			if (a.inDim != b.inDim() || a.outDim != b.outDim())
				throw new IllegalArgumentException("QA adapter " + key + " shape mismatch");
			if (a.inDim % a.groupWidth != 0)
				throw new IllegalArgumentException("QA adapter " + key + " groupWidth misaligned");
		}
	}
}
