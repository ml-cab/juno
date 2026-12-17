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
import java.util.List;
import java.util.logging.Logger;

/**
 * The JinaBERT encoder ({@code general.architecture} {@code jina-bert-v2}: jina-reranker-v1-tiny-en, -turbo-en),
 * served as a reranker only: no position embeddings, symmetric ALiBi in every layer ({@link EncoderAlibiAttention}),
 * separate Q/K/V with biases, post-norm blocks, an exact-GELU gated feed-forward ({@code ffn_gate} activated, times
 * {@code ffn_up}).
 *
 * <pre>
 * x = LayerNorm(tok[id] + type[0])
 * per block:
 *   x = LayerNorm(x + Wo attend_alibi(Wq x + bq, Wk x + bk, Wv x + bv) + bo)
 *   x = LayerNorm(x + Wd (gelu(Wg x) * Wu x) + bd)
 * </pre>
 *
 * Immutable after load.
 */
final class JinaBertEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(JinaBertEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final int vocab;
	private final EmbeddingRows tokenRows;
	private final float[] type0, embNormW, embNormB;
	private final double[] slopes;
	private final Layer[] layers;

	private record Layer(EncoderWeight q, float[] qB, EncoderWeight k, float[] kB, EncoderWeight v, float[] vB,
			EncoderWeight o, float[] oB, float[] ln1w, float[] ln1b, EncoderWeight gate, EncoderWeight up,
			EncoderWeight down, float[] downB, float[] ln2w, float[] ln2b) {
	}

	JinaBertEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
		this.cfg = cfg;
		int h = cfg.width(), ff = cfg.feedForward();
		if (!r.hasTensor("token_embd.weight"))
			throw new UnsupportedModelException("Encoder tensor missing: token_embd.weight");
		long[] te = r.tensorDims("token_embd.weight");
		if (te.length != 2 || te[0] != h)
			throw new UnsupportedModelException("Encoder tensor token_embd.weight has width " + te[0] + ", the config needs " + h);
		this.vocab = Math.toIntExact(te[1]);
		this.tokenRows = new EmbeddingRows(r, "token_embd.weight", h);
		EncoderConfig.requireTensor(r, "token_types.weight", h, cfg.tokenTypes());
		this.type0 = java.util.Arrays.copyOf(r.tensor("token_types.weight"), h);
		this.embNormW = BertEncoderHandler.vec(r, "token_embd_norm.weight", h);
		this.embNormB = BertEncoderHandler.vec(r, "token_embd_norm.bias", h);
		this.slopes = EncoderAlibiAttention.slopes(cfg.heads());
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String p = "blk." + l + ".";
			layers[l] = new Layer(BertEncoderHandler.weight(r, p + "attn_q", h, h), BertEncoderHandler.vec(r, p + "attn_q.bias", h),
					BertEncoderHandler.weight(r, p + "attn_k", h, h), BertEncoderHandler.vec(r, p + "attn_k.bias", h),
					BertEncoderHandler.weight(r, p + "attn_v", h, h), BertEncoderHandler.vec(r, p + "attn_v.bias", h),
					BertEncoderHandler.weight(r, p + "attn_output", h, h), BertEncoderHandler.vec(r, p + "attn_output.bias", h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.bias", h),
					BertEncoderHandler.weight(r, p + "ffn_gate", h, ff), BertEncoderHandler.weight(r, p + "ffn_up", h, ff),
					BertEncoderHandler.weight(r, p + "ffn_down", ff, h), BertEncoderHandler.vec(r, p + "ffn_down.bias", h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.bias", h));
		}
		log.info("jina-bert-v2 encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads()
				+ " heads (ALiBi), context " + cfg.contextLength() + ", vocab " + vocab);
	}

	@Override
	public EncoderConfig config() {
		return cfg;
	}

	@Override
	public float[][] encode(int[] ids) {
		return encodeBatch(List.of(ids)).get(0);
	}

	@Override
	public List<float[][]> encodeBatch(List<int[]> inputs) {
		for (int[] ids : inputs)
			EncoderMath.requireInput(ids, cfg.contextLength(), vocab);
		List<float[][]> out = new java.util.ArrayList<>(inputs.size());
		for (List<int[]> chunk : EncoderMath.chunks(inputs, BertEncoderHandler.MAX_BATCH_ROWS))
			out.addAll(encodeStacked(chunk));
		return out;
	}

	private List<float[][]> encodeStacked(List<int[]> chunk) {
		int[] starts = EncoderMath.starts(chunk);
		int n = starts[starts.length - 1], ff = cfg.feedForward(), heads = cfg.heads(), hd = cfg.headDim();
		float eps = cfg.layerNormEps();
		float[][] x = new float[n][];
		for (int s = 0; s < chunk.size(); s++) {
			int[] ids = chunk.get(s);
			for (int i = 0; i < ids.length; i++) {
				float[] row = type0.clone();
				tokenRows.addRow(ids[i], row);
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNormW, embNormB, eps);
			}
		}
		for (Layer l : layers) {
			float[][] q = EncoderGemm.linear(l.q, x, l.qB);
			float[][] k = EncoderGemm.linear(l.k, x, l.kB);
			float[][] v = EncoderGemm.linear(l.v, x, l.vB);
			float[][] a = EncoderAlibiAttention.attendSegments(q, k, v, starts, heads, hd, slopes);
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.o, a, l.oB), l.ln1w, l.ln1b, eps);
			float[][] g = EncoderGemm.linear(l.gate, x, null), u = EncoderGemm.linear(l.up, x, null);
			CpuThreads.forEach(n, i -> {
				float[] gi = g[i], ui = u[i];
				for (int c = 0; c < ff; c++)
					gi[c] = GteEncoderHandler.gelu(gi[c]) * ui[c];
			});
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.down, g, l.downB), l.ln2w, l.ln2b, eps);
		}
		return EncoderMath.split(x, starts);
	}
}
