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
 * The {@code nomic-bert} encoder (nomic-embed-text): rotary positions, one fused Q/K/V projection, a SiLU-gated
 * feed-forward, no biases in the projections, post-norm blocks.
 *
 * <pre>
 * x = LayerNorm(tok[id] + type[0])
 * per block:
 *   q | k | v = Wqkv x;  q, k = rope(q), rope(k)   (split-half pairs, base from the file)
 *   x = LayerNorm(x + Wo * attend(q, k, v))
 *   x = LayerNorm(x + Wd * (silu(Wg x) * (Wu x)))
 * </pre>
 *
 * The pairing is split-half because that is how the file's converter laid out Q and K; it is not a choice
 * (the other layout loads and gives wrong vectors). Immutable after load.
 */
final class NomicBertEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(NomicBertEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final RopePairing pairing;
	private final int vocab;
	private final float[] tokenEmbd;
	private final float[] type0;
	private final float[] embNormW, embNormB;
	private final Layer[] layers;

	private record Layer(GgufReader.QuantizedTensor qkv, GgufReader.QuantizedTensor o, float[] ln1w, float[] ln1b,
			GgufReader.QuantizedTensor gate, GgufReader.QuantizedTensor up, GgufReader.QuantizedTensor down,
			float[] ln2w, float[] ln2b) {
	}

	NomicBertEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
		this(r, cfg, RopePairing.SPLIT_HALF);
	}

	/** {@code pairing} other than split-half exists only to show, in a test, that it gives wrong vectors. */
	NomicBertEncoderHandler(GgufReader r, EncoderConfig cfg, RopePairing pairing) throws IOException {
		this.cfg = cfg;
		this.pairing = pairing;
		int h = cfg.width(), ff = cfg.feedForward();
		if (!r.hasTensor("token_embd.weight"))
			throw new UnsupportedModelException("Encoder tensor missing: token_embd.weight");
		long[] te = r.tensorDims("token_embd.weight");
		if (te.length != 2 || te[0] != h)
			throw new UnsupportedModelException("Encoder tensor token_embd.weight has width " + te[0] + ", the config needs " + h);
		this.vocab = Math.toIntExact(te[1]);
		EncoderConfig.requireTensor(r, "token_types.weight", h, cfg.tokenTypes());
		this.tokenEmbd = r.tensor("token_embd.weight");
		this.type0 = java.util.Arrays.copyOf(r.tensor("token_types.weight"), h);
		this.embNormW = BertEncoderHandler.vec(r, "token_embd_norm.weight", h);
		this.embNormB = BertEncoderHandler.vec(r, "token_embd_norm.bias", h);
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String p = "blk." + l + ".";
			layers[l] = new Layer(BertEncoderHandler.weight(r, p + "attn_qkv", h, 3 * h),
					BertEncoderHandler.weight(r, p + "attn_output", h, h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.bias", h),
					BertEncoderHandler.weight(r, p + "ffn_gate", h, ff), BertEncoderHandler.weight(r, p + "ffn_up", h, ff),
					BertEncoderHandler.weight(r, p + "ffn_down", ff, h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.bias", h));
		}
		log.info("nomic-bert encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads() + " heads, context "
				+ cfg.contextLength() + ", rope base " + cfg.ropeBase() + ", pooling " + cfg.pooling() + ", vocab " + vocab);
	}

	@Override
	public EncoderConfig config() {
		return cfg;
	}

	@Override
	public float[][] encode(int[] ids) {
		return encodeBatch(java.util.List.of(ids)).get(0);
	}

	@Override
	public java.util.List<float[][]> encodeBatch(java.util.List<int[]> inputs) {
		for (int[] ids : inputs)
			EncoderMath.requireInput(ids, cfg.contextLength(), vocab);
		java.util.List<float[][]> out = new java.util.ArrayList<>(inputs.size());
		for (java.util.List<int[]> chunk : EncoderMath.chunks(inputs, BertEncoderHandler.MAX_BATCH_ROWS))
			out.addAll(encodeStacked(chunk));
		return out;
	}

	/** Every input of {@code chunk} stacked in one row block; positions and attention stay within each input. */
	private java.util.List<float[][]> encodeStacked(java.util.List<int[]> chunk) {
		int[] starts = EncoderMath.starts(chunk);
		int n = starts[starts.length - 1], h = cfg.width(), ff = cfg.feedForward(), heads = cfg.heads(), hd = cfg.headDim();
		float eps = cfg.layerNormEps();
		float[][] x = new float[n][];
		int[] positions = new int[n];
		for (int s = 0; s < chunk.size(); s++) {
			int[] ids = chunk.get(s);
			for (int i = 0; i < ids.length; i++) {
				float[] row = new float[h];
				int t = ids[i] * h;
				for (int c = 0; c < h; c++)
					row[c] = tokenEmbd[t + c] + type0[c];
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNormW, embNormB, eps);
				positions[starts[s] + i] = i;
			}
		}
		for (Layer l : layers) {
			float[][] qkv = EncoderMath.linear(l.qkv, x, 3 * h, h, null);
			float[][] q = EncoderMath.columns(qkv, 0, h);
			float[][] k = EncoderMath.columns(qkv, h, h);
			float[][] v = EncoderMath.columns(qkv, 2 * h, h);
			EncoderMath.rope(q, positions, heads, hd, cfg.ropeBase(), pairing);
			EncoderMath.rope(k, positions, heads, hd, cfg.ropeBase(), pairing);
			float[][] a = EncoderMath.attendSegments(q, k, v, starts, heads, hd);
			EncoderMath.addAndNorm(x, EncoderMath.linear(l.o, a, h, h, null), l.ln1w, l.ln1b, eps);
			float[][] g = EncoderMath.linear(l.gate, x, ff, h, null);
			float[][] u = EncoderMath.linear(l.up, x, ff, h, null);
			for (int i = 0; i < n; i++) {
				float[] gi = g[i], ui = u[i];
				for (int c = 0; c < ff; c++) {
					float z = gi[c];
					ui[c] *= z / (1f + (float) Math.exp(-z));
				}
			}
			EncoderMath.addAndNorm(x, EncoderMath.linear(l.down, u, h, ff, null), l.ln2w, l.ln2b, eps);
		}
		return EncoderMath.split(x, starts);
	}
}
