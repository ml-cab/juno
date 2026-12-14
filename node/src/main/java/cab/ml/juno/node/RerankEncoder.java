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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * A cross-encoder (reranker): reads a query/document pair as one input and returns one relevance score. The
 * encoder runs as for embeddings, then {@link RerankHead} scores the first token. Pairs are token ids in the
 * vocabulary's pair form (the tokenizer builds them). Immutable after load, safe for concurrent calls.
 */
public final class RerankEncoder implements PairScorer {

	private final TextEncoder encoder;
	private final RerankHead head;

	private RerankEncoder(TextEncoder encoder, RerankHead head) {
		this.encoder = encoder;
		this.head = head;
	}

	/** Whether the file is a cross-encoder: it carries a classification head ({@code cls.output.weight}). */
	public static boolean isReranker(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			return isReranker(r);
		}
	}

	static boolean isReranker(GgufReader r) {
		return r.hasTensor(RerankHead.OUTPUT);
	}

	static String isRerankerTensor() {
		return RerankHead.OUTPUT;
	}

	/**
	 * @throws UnsupportedModelException when the file is not a supported encoder, has no classification head, or
	 *                                   its tensors do not match its config (each refusal names the key or tensor)
	 */
	public static RerankEncoder load(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			if (!isReranker(r))
				throw new UnsupportedModelException("Not a reranker: the file has no " + RerankHead.OUTPUT
						+ " (an embedding model is served by the embeddings endpoint)");
			EncoderConfig cfg = EncoderConfig.from(r);
			TextEncoder enc = switch (cfg.architecture()) {
			case "bert" -> new BertEncoderHandler(r, cfg);
			case "new" -> new GteEncoderHandler(r, cfg);
			default -> throw new UnsupportedModelException(
					"No reranker for encoder architecture '" + cfg.architecture() + "' (supported: bert, new)");
			};
			return new RerankEncoder(enc, new RerankHead(r, cfg.width()));
		}
	}

	public EncoderConfig config() {
		return encoder.config();
	}

	@Override
	public int contextLength() {
		return encoder.config().contextLength();
	}

	/**
	 * One score per pair, in order; each equals the score of that pair alone.
	 *
	 * @throws IllegalArgumentException when a pair is empty, longer than the context, or names an id outside the
	 *                                  vocabulary
	 */
	@Override
	public float[] score(List<int[]> pairs) {
		List<float[][]> states = encoder.encodeBatch(pairs);
		List<float[]> first = new ArrayList<>(states.size());
		for (float[][] s : states)
			first.add(s[0]);
		return head.scores(first.toArray(float[][]::new));
	}
}
