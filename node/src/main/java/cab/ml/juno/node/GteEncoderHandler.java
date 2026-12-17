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
 * The GTE encoder ({@code general.architecture} {@code new}: gte-multilingual-reranker-base), served as a reranker
 * only: rotary positions with linear scaling, one fused Q/K/V projection with bias, an exact-GELU gated feed-forward
 * whose fused projection holds the up half first and the gate half second, post-norm blocks.
 *
 * <pre>
 * x = LayerNorm(tok[id] + type[0])
 * per block:
 *   q | k | v = Wqkv x + bqkv;  q, k = rope(q), rope(k)   (split-half, angle pos * base^(-2j/d) / factor)
 *   x = LayerNorm(x + Wo attend(q, k, v) + bo)
 *   u | g = Wug x;  x = LayerNorm(x + Wd (gelu(g) * u) + bd)
 * </pre>
 *
 * The token table stays in the file's type and is read a row at a time ({@link EmbeddingRows}). Immutable after load.
 */
final class GteEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(GteEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final int vocab;
	private final EmbeddingRows tokenRows;
	private final float[] type0;
	private final float[] embNormW, embNormB;
	private final double[] invFreq;
	private final Layer[] layers;

	private record Layer(EncoderWeight qkv, float[] qkvB, EncoderWeight o, float[] oB, float[] ln1w, float[] ln1b,
			EncoderWeight upGate, EncoderWeight down, float[] downB, float[] ln2w, float[] ln2b) {
	}

	GteEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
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
		int hd = cfg.headDim();
		this.invFreq = new double[hd / 2];
		for (int j = 0; j < invFreq.length; j++)
			invFreq[j] = 1.0 / (Math.pow(cfg.ropeBase(), (2.0 * j) / hd) * cfg.ropeScale());
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String p = "blk." + l + ".";
			layers[l] = new Layer(BertEncoderHandler.weight(r, p + "attn_qkv", h, 3 * h),
					BertEncoderHandler.vec(r, p + "attn_qkv.bias", 3 * h),
					BertEncoderHandler.weight(r, p + "attn_output", h, h),
					BertEncoderHandler.vec(r, p + "attn_output.bias", h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "attn_output_norm.bias", h),
					BertEncoderHandler.weight(r, p + "ffn_up", h, 2 * ff),
					BertEncoderHandler.weight(r, p + "ffn_down", ff, h),
					BertEncoderHandler.vec(r, p + "ffn_down.bias", h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.weight", h),
					BertEncoderHandler.vec(r, p + "layer_output_norm.bias", h));
		}
		log.info("gte encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads() + " heads, context "
				+ cfg.contextLength() + ", rope base " + cfg.ropeBase() + " linear factor " + cfg.ropeScale() + ", vocab "
				+ vocab);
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

	/** Every input of {@code chunk} stacked in one row block; positions and attention stay within each input. */
	private List<float[][]> encodeStacked(List<int[]> chunk) {
		int[] starts = EncoderMath.starts(chunk);
		int n = starts[starts.length - 1], h = cfg.width(), ff = cfg.feedForward(), heads = cfg.heads(), hd = cfg.headDim();
		float eps = cfg.layerNormEps();
		float[][] x = new float[n][];
		int[] positions = new int[n];
		int longest = 0;
		for (int s = 0; s < chunk.size(); s++) {
			int[] ids = chunk.get(s);
			longest = Math.max(longest, ids.length);
			for (int i = 0; i < ids.length; i++) {
				float[] row = type0.clone();
				tokenRows.addRow(ids[i], row);
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNormW, embNormB, eps);
				positions[starts[s] + i] = i;
			}
		}
		float[][] cosSin = rotations(longest);
		for (Layer l : layers) {
			float[][] qkv = EncoderGemm.linear(l.qkv, x, l.qkvB);
			float[][] q = EncoderMath.columns(qkv, 0, h);
			float[][] k = EncoderMath.columns(qkv, h, h);
			float[][] v = EncoderMath.columns(qkv, 2 * h, h);
			rotate(q, positions, cosSin, heads, hd);
			rotate(k, positions, cosSin, heads, hd);
			float[][] a = EncoderMath.attendSegments(q, k, v, starts, heads, hd);
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.o, a, l.oB), l.ln1w, l.ln1b, eps);
			float[][] ug = EncoderGemm.linear(l.upGate, x, null);
			float[][] gated = new float[n][];
			CpuThreads.forEach(n, i -> {
				float[] row = ug[i], g = new float[ff];
				for (int c = 0; c < ff; c++)
					g[c] = gelu(row[ff + c]) * row[c];
				gated[i] = g;
			});
			EncoderMath.addAndNorm(x, EncoderGemm.linear(l.down, gated, l.downB), l.ln2w, l.ln2b, eps);
		}
		return EncoderMath.split(x, starts);
	}

	/** Row {@code pos}: cos, sin of every frequency, interleaved; positions 0..longest-1. */
	private float[][] rotations(int longest) {
		float[][] t = new float[longest][2 * invFreq.length];
		for (int pos = 0; pos < longest; pos++)
			for (int j = 0; j < invFreq.length; j++) {
				double ang = pos * invFreq[j];
				t[pos][2 * j] = (float) Math.cos(ang);
				t[pos][2 * j + 1] = (float) Math.sin(ang);
			}
		return t;
	}

	/** Split-half rotation of every head of every row at its position. */
	private static void rotate(float[][] x, int[] positions, float[][] cosSin, int heads, int hd) {
		int half = hd / 2;
		for (int i = 0; i < x.length; i++) {
			float[] cs = cosSin[positions[i]], row = x[i];
			for (int h = 0; h < heads; h++) {
				int o = h * hd;
				for (int j = 0; j < half; j++) {
					float c = cs[2 * j], s = cs[2 * j + 1], a = row[o + j], b = row[o + j + half];
					row[o + j] = a * c - b * s;
					row[o + j + half] = a * s + b * c;
				}
			}
		}
	}

	/** Exact GELU, {@code z/2 (1 + erf(z / sqrt 2))}, in double. */
	static float gelu(float z) {
		return (float) (0.5 * z * (1 + erf(z / Math.sqrt(2))));
	}

	/**
	 * erf in double from {@code erfc(x) = t exp(-x^2 - 1.26551223 + t P(t))}, {@code t = 1/(1 + x/2)} (Numerical
	 * Recipes' Chebyshev fit): relative error below 1.2e-7 everywhere, within float precision.
	 */
	static double erf(double x) {
		double z = Math.abs(x), t = 1 / (1 + 0.5 * z);
		double erfc = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
				+ t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
						+ t * (-0.82215223 + t * 0.17087277)))))))));
		return x >= 0 ? 1 - erfc : erfc - 1;
	}
}
