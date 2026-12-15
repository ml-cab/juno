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
import java.util.logging.Logger;

/**
 * The {@code bert} encoder (bge-small, all-MiniLM, the XLM-RoBERTa rerankers and their kin): learned absolute
 * positions, Q/K/V projections with biases (separate, or fused as {@code attn_qkv} rows Q|K|V), GELU
 * feed-forward with biases, post-norm blocks. The token-type table may hold one row ({@code [width]}).
 *
 * <pre>
 * x = LayerNorm(tok[id] + type[0] + pos[i])
 * per block:
 *   x = LayerNorm(x + Wo * attend(Wq x + bq, Wk x + bk, Wv x + bv) + bo)
 *   x = LayerNorm(x + Wd * gelu(Wu x + bu) + bd)
 * </pre>
 *
 * Output: the final states, one row per token; no final norm. Weights are decoded to float once at load
 * ({@link EncoderWeight}) and multiplied over the whole sequence at once ({@link EncoderGemm}). Immutable after load.
 */
final class BertEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(BertEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final int vocab;
	private final EmbeddingRows tokenEmbd;
	private final float[] positionEmbd;
	private final float[] type0;
	/** Type 1 row and the pair separator: a pair input switches to type 1 after its first separator; -1 when off. */
	private final float[] type1;
	private final int pairSep;
	/** {@code --encoderGelu}, read once at load. */
	private final boolean exactGelu = EncoderGelu.configured() == EncoderGelu.Mode.EXACT;
	private final float[] embNormW, embNormB;
	private final Layer[] layers;

	/** {@code qkv}/{@code qkvb} set for fused files (then q, k, v and their biases are null), else the three. */
	private record Layer(EncoderWeight qkv, float[] qkvb, EncoderWeight q, float[] qb,
			EncoderWeight k, float[] kb, EncoderWeight v, float[] vb,
			EncoderWeight o, float[] ob, float[] ln1w,
			float[] ln1b, EncoderWeight up, float[] upb, EncoderWeight down, float[] downb,
			float[] ln2w, float[] ln2b) {
	}

	BertEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
		this(r, cfg, -1);
	}

	/**
	 * @param pairSep the {@code [SEP]} id of a cross-encoder reading BERT pairs: tokens after an input's first
	 *                {@code [SEP]} take token type 1 (the file needs two types); -1 for single texts (type 0)
	 */
	BertEncoderHandler(GgufReader r, EncoderConfig cfg, int pairSep) throws IOException {
		this.cfg = cfg;
		this.pairSep = pairSep;
		int h = cfg.width(), ff = cfg.feedForward();
		this.tokenEmbd = new EmbeddingRows(r, "token_embd.weight", h);
		this.vocab = tokenEmbd.rows();
		EncoderConfig.requireTensor(r, "position_embd.weight", h, cfg.contextLength());
		if (cfg.tokenTypes() == 1 && r.hasTensor("token_types.weight") && r.tensorDims("token_types.weight").length == 1)
			EncoderConfig.requireTensor(r, "token_types.weight", h);
		else
			EncoderConfig.requireTensor(r, "token_types.weight", h, cfg.tokenTypes());
		EncoderConfig.requireTensor(r, "token_embd_norm.weight", h);
		EncoderConfig.requireTensor(r, "token_embd_norm.bias", h);
		this.positionEmbd = r.tensor("position_embd.weight");
		this.type0 = java.util.Arrays.copyOf(r.tensor("token_types.weight"), h);
		if (pairSep >= 0 && cfg.tokenTypes() < 2)
			throw new UnsupportedModelException("A BERT pair needs two token types; the file has " + cfg.tokenTypes());
		this.type1 = pairSep >= 0 ? java.util.Arrays.copyOfRange(r.tensor("token_types.weight"), h, 2 * h) : null;
		this.embNormW = r.tensor("token_embd_norm.weight");
		this.embNormB = r.tensor("token_embd_norm.bias");
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String p = "blk." + l + ".";
			boolean fused = r.hasTensor(p + "attn_qkv.weight");
			layers[l] = new Layer(fused ? weight(r, p + "attn_qkv", h, 3 * h) : null,
					fused ? vec(r, p + "attn_qkv.bias", 3 * h) : null,
					fused ? null : weight(r, p + "attn_q", h, h), fused ? null : vec(r, p + "attn_q.bias", h),
					fused ? null : weight(r, p + "attn_k", h, h), fused ? null : vec(r, p + "attn_k.bias", h),
					fused ? null : weight(r, p + "attn_v", h, h), fused ? null : vec(r, p + "attn_v.bias", h),
					weight(r, p + "attn_output", h, h), vec(r, p + "attn_output.bias", h),
					vec(r, p + "attn_output_norm.weight", h), vec(r, p + "attn_output_norm.bias", h),
					weight(r, p + "ffn_up", h, ff), vec(r, p + "ffn_up.bias", ff), weight(r, p + "ffn_down", ff, h),
					vec(r, p + "ffn_down.bias", h), vec(r, p + "layer_output_norm.weight", h),
					vec(r, p + "layer_output_norm.bias", h));
		}
		log.info("bert encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads() + " heads, context "
				+ cfg.contextLength() + ", pooling " + cfg.pooling() + ", vocab " + vocab + ", GELU "
				+ (exactGelu ? "exact" : "tanh"));
	}

	/** A weight with {@code in} inputs (innermost dim) and {@code out} outputs, decoded to float once. */
	static EncoderWeight weight(GgufReader r, String base, int in, int out) throws IOException {
		return EncoderWeight.load(r, base, in, out);
	}

	static float[] vec(GgufReader r, String name, int n) throws IOException {
		EncoderConfig.requireTensor(r, name, n);
		return r.tensor(name);
	}

	@Override
	public EncoderConfig config() {
		return cfg;
	}

	/**
	 * Most tokens one stacked batch holds ({@code -Djuno.encoder.batchRows}, default 512); larger requests run in
	 * consecutive batches. 1 encodes every input alone.
	 */
	static final int MAX_BATCH_ROWS = Math.max(1, Integer.getInteger("juno.encoder.batchRows", 512));

	@Override
	public float[][] encode(int[] ids) {
		return encodeBatch(java.util.List.of(ids)).get(0);
	}

	@Override
	public java.util.List<float[][]> encodeBatch(java.util.List<int[]> inputs) {
		for (int[] ids : inputs)
			EncoderMath.requireInput(ids, cfg.contextLength(), vocab);
		java.util.List<float[][]> out = new java.util.ArrayList<>(inputs.size());
		for (java.util.List<int[]> chunk : EncoderMath.chunks(inputs, MAX_BATCH_ROWS))
			out.addAll(encodeStacked(chunk));
		return out;
	}

	/** Every input of {@code chunk} stacked in one row block; attention stays within each input. */
	private java.util.List<float[][]> encodeStacked(java.util.List<int[]> chunk) {
		int[] starts = EncoderMath.starts(chunk);
		int n = starts[starts.length - 1], h = cfg.width(), ff = cfg.feedForward();
		float eps = cfg.layerNormEps();
		float[][] x = new float[n][];
		for (int s = 0; s < chunk.size(); s++) {
			int[] ids = chunk.get(s);
			float[] type = type0;
			for (int i = 0; i < ids.length; i++) {
				float[] row = new float[h];
				tokenEmbd.addRow(ids[i], row);
				int p = i * h;
				for (int c = 0; c < h; c++)
					row[c] = row[c] + type[c] + positionEmbd[p + c];
				if (type1 != null && type == type0 && ids[i] == pairSep)
					type = type1; // the first [SEP] is still type 0
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNormW, embNormB, eps);
			}
		}
		for (Layer l : layers) {
			float[][] q, k, v;
			if (l.qkv != null) {
				float[][] qkv = EncoderGemm.linear(l.qkv, x, l.qkvb);
				q = EncoderMath.columns(qkv, 0, h);
				k = EncoderMath.columns(qkv, h, h);
				v = EncoderMath.columns(qkv, 2 * h, h);
			} else {
				q = EncoderGemm.linear(l.q, x, l.qb);
				k = EncoderGemm.linear(l.k, x, l.kb);
				v = EncoderGemm.linear(l.v, x, l.vb);
			}
			float[][] a = EncoderMath.attendSegments(q, k, v, starts, cfg.heads(), cfg.headDim());
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.o, a, l.ob), l.ln1w, l.ln1b, eps);
			float[][] u = EncoderGemm.linear(l.up, x, l.upb);
			if (exactGelu)
				EncoderGelu.exactInPlace(u);
			else
				EncoderMath.geluInPlace(u);
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.down, u, l.downb), l.ln2w, l.ln2b, eps);
		}
		return EncoderMath.split(x, starts);
	}
}
