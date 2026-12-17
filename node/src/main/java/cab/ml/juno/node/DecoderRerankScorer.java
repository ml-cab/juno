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
import java.util.concurrent.atomic.AtomicLong;

/**
 * A decoder reranker (Qwen3-Reranker): a {@code qwen3} decoder whose file declares rank pooling
 * ({@code pooling_type} 4), a classification head {@code cls.output.weight} of two rows labelled {@code yes} and
 * {@code no}, and its prompt template ({@code tokenizer.chat_template.rerank}). A pair is the filled template; the
 * decoder reads it causally, and the final-norm hidden state of its last token is scored against both rows.
 * The score is {@code yes - no}, the log-odds of "yes" (the probability is its sigmoid), higher is more relevant.
 *
 * <p>The handler is loaded score-only: the token table stays in the file's type, read a row at a time, and no LM
 * head is loaded. Each pair is prefilled in one batch except its last token, whose hidden state then comes from the KV the
 * prefill left; the pair's KV is freed afterwards. Pairs run one after another (the handler's KV is keyed by
 * request); a call is thread-safe.
 */
public final class DecoderRerankScorer implements PairScorer {

	static final long RANK_POOLING = 4;

	private final ForwardPassHandler handler;
	private final ShardContext context;
	private final float[] yes, no;
	private final int contextLength;
	private final AtomicLong requests = new AtomicLong();

	private DecoderRerankScorer(ForwardPassHandler handler, ShardContext context, float[] yes, float[] no,
			int contextLength) {
		this.handler = handler;
		this.context = context;
		this.yes = yes;
		this.no = no;
		this.contextLength = contextLength;
	}

	/** Whether the file is a decoder reranker this class runs (see the class comment). */
	public static boolean isReranker(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			return isReranker(r);
		}
	}

	static boolean isReranker(GgufReader r) {
		String arch = r.metaString("general.architecture");
		return arch != null && arch.strip().equalsIgnoreCase("qwen3")
				&& r.metaLong(arch.strip().toLowerCase() + ".pooling_type", -1) == RANK_POOLING
				&& r.hasTensor(RerankHead.OUTPUT) && r.metaString("tokenizer.chat_template.rerank") != null;
	}

	/**
	 * @throws UnsupportedModelException naming the key or tensor when the file is not a decoder reranker, or its head
	 *                                   is not two rows labelled yes and no over the hidden width
	 */
	public static DecoderRerankScorer load(Path modelPath) throws IOException {
		LlamaConfig cfg;
		float[] yes, no;
		int ctxLen;
		try (GgufReader r = GgufReader.open(modelPath)) {
			if (!isReranker(r))
				throw new UnsupportedModelException("Not a decoder reranker: needs general.architecture qwen3, "
						+ "pooling_type 4 (rank), " + RerankHead.OUTPUT + " and tokenizer.chat_template.rerank");
			cfg = LlamaConfig.from(r);
			ctxLen = r.metaInt("qwen3.context_length", 32768);
			long[] dims = r.tensorDims(RerankHead.OUTPUT);
			if (dims.length != 2 || dims[0] != cfg.hiddenDim() || dims[1] != 2)
				throw new UnsupportedModelException("Reranker tensor " + RerankHead.OUTPUT + " has shape "
						+ java.util.Arrays.toString(dims) + "; two rows (yes, no) over width " + cfg.hiddenDim()
						+ " are supported");
			Object[] labels = (Object[]) r.meta("qwen3.classifier.output_labels");
			int y = indexOf(labels, "yes"), n = indexOf(labels, "no");
			if (y < 0 || n < 0)
				throw new UnsupportedModelException(
						"qwen3.classifier.output_labels must name the rows yes and no; this file has "
								+ java.util.Arrays.toString(labels));
			float[] head = r.tensor(RerankHead.OUTPUT);
			int h = cfg.hiddenDim();
			yes = java.util.Arrays.copyOfRange(head, y * h, (y + 1) * h);
			no = java.util.Arrays.copyOfRange(head, n * h, (n + 1) * h);
		}
		ShardContext ctx = new ShardContext("rerank", 0, cfg.numLayers(), true, true, cfg.vocabSize(), cfg.hiddenDim(),
				cfg.numHeads());
		ForwardPassHandler handler = Qwen3TransformerHandler.loadScoreOnly(modelPath, ctx);
		return new DecoderRerankScorer(handler, ctx, yes, no, ctxLen);
	}

	private static int indexOf(Object[] labels, String label) {
		if (labels != null)
			for (int i = 0; i < labels.length; i++)
				if (label.equals(labels[i]))
					return i;
		return -1;
	}

	@Override
	public int contextLength() {
		return contextLength;
	}

	@Override
	public float[] score(List<int[]> pairs) {
		for (int[] ids : pairs)
			if (ids.length == 0 || ids.length > contextLength)
				throw new IllegalArgumentException("A pair has " + ids.length + " tokens; this reranker reads 1 to "
						+ contextLength + " tokens per pair");
		float[] out = new float[pairs.size()];
		for (int i = 0; i < out.length; i++)
			out[i] = scoreOne(pairs.get(i));
		return out;
	}

	private float scoreOne(int[] ids) {
		String id = "rerank-" + requests.incrementAndGet();
		try {
			int n = ids.length;
			if (n > 1)
				handler.forwardBatch(BatchForwardRequest.withTokens(id, java.util.Arrays.copyOf(ids, n - 1), 0), context);
			float[] hidden = handler.lastRmsHiddenForEmbedding(ForwardRequest.withTokens(id, ids, n - 1), context)
					.orElseThrow(() -> new IllegalStateException("the decoder exposes no final hidden state"));
			double y = 0, no2 = 0;
			for (int c = 0; c < hidden.length; c++) {
				y += (double) yes[c] * hidden[c];
				no2 += (double) no[c] * hidden[c];
			}
			return (float) (y - no2);
		} finally {
			handler.evict(id);
		}
	}
}
