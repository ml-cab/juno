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

/**
 * A text encoder (embedding model): reads one whole input at once with bidirectional attention and returns
 * one hidden state per token. No sampling, no KV cache, no logits; the caller pools the states.
 *
 * <p>Implementations are immutable after load and safe to call from several threads at once.
 */
public interface TextEncoder {

	EncoderConfig config();

	/**
	 * @param tokenIds the full input, {@code [CLS]} ... {@code [SEP]} included; at most
	 *                 {@link EncoderConfig#contextLength()} ids (the caller refuses longer inputs)
	 * @return {@code [tokenIds.length][config().width()]} final hidden states
	 */
	float[][] encode(int[] tokenIds);

	/**
	 * Several inputs at once: each result equals {@link #encode} of that input alone; implementations share the
	 * weight passes across inputs.
	 */
	default java.util.List<float[][]> encodeBatch(java.util.List<int[]> inputs) {
		java.util.List<float[][]> out = new java.util.ArrayList<>(inputs.size());
		for (int[] ids : inputs)
			out.add(encode(ids));
		return out;
	}
}
