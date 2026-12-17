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
import java.util.List;

/**
 * A cross-encoder (reranker): reads a query/document pair as one input and returns one relevance score. The
 * encoder runs as for embeddings, then {@link RerankHead} scores the first token ({@code bert}, {@code new}), or
 * {@link ModernBertRerankHead} the mean of every token ({@code modern-bert}). Pairs are token ids in the
 * vocabulary's pair form (the tokenizer builds them). Immutable after load, safe for concurrent calls.
 */
public final class RerankEncoder implements PairScorer {

	private final TextEncoder encoder;
	private final java.util.function.Function<List<float[][]>, float[]> head;

	private RerankEncoder(TextEncoder encoder, java.util.function.Function<List<float[][]>, float[]> head) {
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
		return r.hasTensor(RerankHead.OUTPUT) || isPoolerLostJina(r);
	}

	/**
	 * A BERT WordPiece cross-encoder file whose pooler was lost in conversion (the public ms-marco-MiniLM files): a
	 * one-output {@code cls.output} and no {@code cls} dense layer. The model scores with the pooler.
	 */
	static boolean isPoolerLostBert(GgufReader r) {
		return "bert".equals(r.metaString("general.architecture")) && "bert".equals(r.metaString("tokenizer.ggml.model"))
				&& r.hasTensor(RerankHead.OUTPUT) && !r.hasTensor("cls.weight");
	}

	/** A JinaBERT v1 reranker file: its one-output classifier is {@code cls} itself (the pooler was lost in conversion). */
	static boolean isPoolerLostJina(GgufReader r) {
		if (!"jina-bert-v2".equals(r.metaString("general.architecture")) || !r.hasTensor("cls.weight") || r.hasTensor(RerankHead.OUTPUT))
			return false;
		long[] d = r.tensorDims("cls.weight");
		return d.length == 1 || (d.length == 2 && d[1] == 1);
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
			case "bert" -> isPoolerLostBert(r)
					? new BertEncoderHandler(r, cfg, (int) r.metaLong("tokenizer.ggml.seperator_token_id",
							r.metaLong("tokenizer.ggml.eos_token_id", -1)))
					: new BertEncoderHandler(r, cfg);
			case "new" -> new GteEncoderHandler(r, cfg);
			case "modern-bert" -> new ModernBertEncoderHandler(r, cfg);
			case "jina-bert-v2" -> new JinaBertEncoderHandler(r, cfg);
			default -> throw new UnsupportedModelException(
					"No reranker for encoder architecture '" + cfg.architecture() + "' (supported: bert, new, modern-bert, jina-bert-v2)");
			};
			if (cfg.architecture().equals("jina-bert-v2") || isPoolerLostBert(r)) {
				PooledRerankHead pooled = new PooledRerankHead(r, modelPath, cfg.width(),
						cfg.architecture().equals("bert") ? "cls.output" : "cls");
				return new RerankEncoder(enc, states -> pooled.scores(firstRows(states)));
			}
			if (cfg.architecture().equals("modern-bert")) {
				ModernBertRerankHead mean = new ModernBertRerankHead(r, cfg.width(), cfg.layerNormEps());
				return new RerankEncoder(enc, mean::scores);
			}
			RerankHead first = new RerankHead(r, cfg.width());
			return new RerankEncoder(enc, states -> first.scores(firstRows(states)));
		}
	}

	private static float[][] firstRows(List<float[][]> states) {
		float[][] rows = new float[states.size()][];
		for (int i = 0; i < rows.length; i++)
			rows[i] = states.get(i)[0];
		return rows;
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
		return head.apply(encoder.encodeBatch(pairs));
	}
}
