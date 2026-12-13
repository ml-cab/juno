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

import java.util.ArrayList;
import java.util.List;

/**
 * What each entry point does with a dedicated embedding model or a reranker (an encoder file): local mode runs it, every
 * surface that generates text refuses it with one message, and flags that cannot apply either refuse or print
 * one notice. A pure decision, so every row is tested without a model file.
 */
public final class EncoderSurfaces {

	/** The entry point that opened the file. */
	public enum Mode {
		LOCAL, CLUSTER, LORA_TRAIN, MERGE, COORDINATOR
	}

	/**
	 * The flags that bear on an encoder.
	 *
	 * @param loraPlay     {@code --lora-play} given
	 * @param mmproj       {@code --mmproj-path} given
	 * @param schedule     {@code --schedule}, or null
	 * @param prefillBatch {@code --prefill-batch}, or null
	 * @param useGpu       GPU use allowed (false with {@code --cpu})
	 * @param gpuLayers    {@code --gpu-layers}, or null
	 * @param parallel     {@code --parallel}, or null
	 * @param pooling      {@code --pooling}, or null
	 */
	public record Flags(boolean loraPlay, boolean mmproj, String schedule, Integer prefillBatch, boolean useGpu,
			String gpuLayers, Integer parallel, String pooling) {
	}

	/** {@code refusal} null: run, after printing {@code notices}. */
	public record Decision(String refusal, List<String> notices) {
	}

	private EncoderSurfaces() {
	}

	public static Decision decide(Mode mode, Flags f, String modelName) {
		return decide(mode, f, modelName, false);
	}

	/** {@link #decide(Mode, Flags, String)} for an embedding model ({@code reranker} false) or a reranker. */
	public static Decision decide(Mode mode, Flags f, String modelName, boolean reranker) {
		String what = modelName + (reranker ? " is a reranker (cross-encoder): " : " is an embedding model (text encoder): ");
		String kind = reranker ? "rerankers" : "embedding models";
		String refusal = switch (mode) {
		case CLUSTER -> what + "cluster mode generates text across nodes; serve it with ./juno local "
				+ (reranker ? "(POST /v1/rerank, rerank console)." : "(POST /v1/embeddings, embed console).");
		case LORA_TRAIN -> what + "LoRA training tunes text generation; serve it with ./juno local.";
		case MERGE -> what + "merge bakes a LoRA adapter into a text-generation model; serve it with ./juno local.";
		case COORDINATOR -> what + "the standalone coordinator serves text generation; serve it with ./juno local.";
		case LOCAL -> null;
		};
		if (refusal == null && f.loraPlay())
			refusal = what + "--lora-play applies adapters to text generation and is not supported for it.";
		if (refusal == null && f.mmproj())
			refusal = what + "--mmproj-path pairs a vision projector with a text-generation model and is not supported for it.";
		if (refusal == null && f.schedule() != null && f.schedule().strip().equalsIgnoreCase("continuous"))
			refusal = what + "--schedule continuous batches decode steps; an encoder reads each input once. "
					+ "Leave --schedule unset.";
		if (refusal == null && f.prefillBatch() != null)
			refusal = what + "--prefill-batch sizes chunked prefill; an encoder reads each input whole. Leave it unset.";
		List<String> notices = new ArrayList<>();
		if (refusal == null) {
			if (f.useGpu() && f.gpuLayers() != null && !f.gpuLayers().strip().equals("0"))
				notices.add("--gpu-layers " + f.gpuLayers().strip()
						+ ": " + kind + " run on the CPU in this release; no layer is offloaded.");
			if (f.parallel() != null && f.parallel() > 1)
				notices.add("--parallel " + f.parallel() + ": " + (reranker ? "rerank" : "embedding")
						+ " requests run each on its own request thread, not in decode batches; the value does not apply.");
			if (f.pooling() != null)
				notices.add("--pooling " + f.pooling() + (reranker
						? ": a reranker scores the first token through its classification head; the value does not apply."
						: ": the model's own pooling is the server default for an embedding model; send x_juno_pooling "
								+ "per request to override it."));
		}
		return new Decision(refusal, List.copyOf(notices));
	}
}
