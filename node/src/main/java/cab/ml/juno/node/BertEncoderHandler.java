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
 * The {@code bert} encoder (bge-small, all-MiniLM and their kin): learned absolute positions, separate Q/K/V
 * projections with biases, GELU feed-forward with biases, post-norm blocks.
 *
 * <pre>
 * x = LayerNorm(tok[id] + type[0] + pos[i])
 * per block:
 *   x = LayerNorm(x + Wo * attend(Wq x + bq, Wk x + bk, Wv x + bv) + bo)
 *   x = LayerNorm(x + Wd * gelu(Wu x + bu) + bd)
 * </pre>
 *
 * Output: the final states, one row per token; no final norm. Weights stay in the file's type and are
 * multiplied over the whole sequence at once. Immutable after load.
 */
final class BertEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(BertEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final int vocab;
	private final float[] tokenEmbd;
	private final float[] positionEmbd;
	private final float[] type0;
	private final float[] embNormW, embNormB;
	private final Layer[] layers;

	private record Layer(GgufReader.QuantizedTensor q, float[] qb, GgufReader.QuantizedTensor k, float[] kb,
			GgufReader.QuantizedTensor v, float[] vb, GgufReader.QuantizedTensor o, float[] ob, float[] ln1w,
			float[] ln1b, GgufReader.QuantizedTensor up, float[] upb, GgufReader.QuantizedTensor down, float[] downb,
			float[] ln2w, float[] ln2b) {
	}

	BertEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
		this.cfg = cfg;
		int h = cfg.width(), ff = cfg.feedForward();
		if (!r.hasTensor("token_embd.weight"))
			throw new UnsupportedModelException("Encoder tensor missing: token_embd.weight");
		long[] te = r.tensorDims("token_embd.weight");
		if (te.length != 2 || te[0] != h)
			throw new UnsupportedModelException("Encoder tensor token_embd.weight has width " + te[0] + ", the config needs " + h);
		this.vocab = Math.toIntExact(te[1]);
		EncoderConfig.requireTensor(r, "position_embd.weight", h, cfg.contextLength());
		EncoderConfig.requireTensor(r, "token_types.weight", h, cfg.tokenTypes());
		EncoderConfig.requireTensor(r, "token_embd_norm.weight", h);
		EncoderConfig.requireTensor(r, "token_embd_norm.bias", h);
		this.tokenEmbd = r.tensor("token_embd.weight");
		this.positionEmbd = r.tensor("position_embd.weight");
		this.type0 = java.util.Arrays.copyOf(r.tensor("token_types.weight"), h);
		this.embNormW = r.tensor("token_embd_norm.weight");
		this.embNormB = r.tensor("token_embd_norm.bias");
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String p = "blk." + l + ".";
			layers[l] = new Layer(weight(r, p + "attn_q", h, h), vec(r, p + "attn_q.bias", h),
					weight(r, p + "attn_k", h, h), vec(r, p + "attn_k.bias", h), weight(r, p + "attn_v", h, h),
					vec(r, p + "attn_v.bias", h), weight(r, p + "attn_output", h, h), vec(r, p + "attn_output.bias", h),
					vec(r, p + "attn_output_norm.weight", h), vec(r, p + "attn_output_norm.bias", h),
					weight(r, p + "ffn_up", h, ff), vec(r, p + "ffn_up.bias", ff), weight(r, p + "ffn_down", ff, h),
					vec(r, p + "ffn_down.bias", h), vec(r, p + "layer_output_norm.weight", h),
					vec(r, p + "layer_output_norm.bias", h));
		}
		log.info("bert encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads() + " heads, context "
				+ cfg.contextLength() + ", pooling " + cfg.pooling() + ", vocab " + vocab);
	}

	/** A weight with {@code in} inputs (innermost dim) and {@code out} outputs, kept in the file's type. */
	static GgufReader.QuantizedTensor weight(GgufReader r, String base, int in, int out) throws IOException {
		EncoderConfig.requireTensor(r, base + ".weight", in, out);
		return r.tensorRaw(base + ".weight");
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
			for (int i = 0; i < ids.length; i++) {
				float[] row = new float[h];
				int t = ids[i] * h, p = i * h;
				for (int c = 0; c < h; c++)
					row[c] = tokenEmbd[t + c] + type0[c] + positionEmbd[p + c];
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNormW, embNormB, eps);
			}
		}
		for (Layer l : layers) {
			float[][] q = EncoderMath.linear(l.q, x, h, h, l.qb);
			float[][] k = EncoderMath.linear(l.k, x, h, h, l.kb);
			float[][] v = EncoderMath.linear(l.v, x, h, h, l.vb);
			float[][] a = EncoderMath.attendSegments(q, k, v, starts, cfg.heads(), cfg.headDim());
			EncoderMath.addAndNorm(x, EncoderMath.linear(l.o, a, h, h, l.ob), l.ln1w, l.ln1b, eps);
			float[][] u = EncoderMath.linear(l.up, x, ff, h, l.upb);
			for (float[] row : u)
				for (int c = 0; c < ff; c++)
					row[c] = Phi2TransformerHandler.gelu(row[c]);
			EncoderMath.addAndNorm(x, EncoderMath.linear(l.down, u, h, ff, l.downb), l.ln2w, l.ln2b, eps);
		}
		return EncoderMath.split(x, starts);
	}
}
