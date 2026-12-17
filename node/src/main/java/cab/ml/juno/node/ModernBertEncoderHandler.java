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
 * The ModernBERT encoder ({@code general.architecture} {@code modern-bert}: gte-reranker-modernbert-base), served as a
 * reranker only: pre-norm blocks without biases, LayerNorm without bias, one fused Q/K/V projection, split-half
 * rotary positions, and attention that alternates between global layers (every {@code sliding_window_pattern}-th,
 * starting with the first; base {@code rope.freq_base}) and local layers (a symmetric window of
 * {@code sliding_window / 2} positions each side; base {@code rope.freq_base_swa}); an exact-GELU gated
 * feed-forward whose fused projection holds the activated half first.
 *
 * <pre>
 * x = LayerNorm(tok[id])
 * per block l:
 *   h = l == 0 ? x : LayerNorm(x);  q | k | v = Wqkv h;  q, k = rope(q), rope(k)
 *   x = x + Wo attend(q, k, v)          (global, or within the window)
 *   u | g = Wi LayerNorm(x);  x = x + Wd (gelu(u) * g)
 * x = LayerNorm(x)
 * </pre>
 *
 * The token table stays in the file's type and is read a row at a time ({@link EmbeddingRows}). Immutable after load.
 */
final class ModernBertEncoderHandler implements TextEncoder {

	private static final Logger log = Logger.getLogger(ModernBertEncoderHandler.class.getName());

	private final EncoderConfig cfg;
	private final int vocab, half, pattern;
	private final float localBase;
	private final EmbeddingRows tokenRows;
	private final float[] embNorm, outNorm;
	private final Layer[] layers;

	private record Layer(float[] attnNorm, EncoderWeight qkv, EncoderWeight o, float[] ffnNorm, EncoderWeight up,
			EncoderWeight down) {
	}

	ModernBertEncoderHandler(GgufReader r, EncoderConfig cfg) throws IOException {
		this.cfg = cfg;
		int h = cfg.width(), ff = cfg.feedForward();
		String p = cfg.architecture() + ".";
		if (!r.hasTensor("token_embd.weight"))
			throw new UnsupportedModelException("Encoder tensor missing: token_embd.weight");
		long[] te = r.tensorDims("token_embd.weight");
		if (te.length != 2 || te[0] != h)
			throw new UnsupportedModelException("Encoder tensor token_embd.weight has width " + te[0] + ", the config needs " + h);
		this.vocab = Math.toIntExact(te[1]);
		long window = r.metaLong(p + "attention.sliding_window", -1);
		long every = r.metaLong(p + "attention.sliding_window_pattern", -1);
		this.localBase = r.metaFloat(p + "rope.freq_base_swa", Float.NaN);
		if (window <= 0 || every <= 0 || !(localBase > 0f))
			throw new UnsupportedModelException(p + "attention.sliding_window, " + p
					+ "attention.sliding_window_pattern and " + p + "rope.freq_base_swa are required (read " + window
					+ ", " + every + ", " + localBase + ")");
		this.half = Math.toIntExact(window / 2);
		this.pattern = Math.toIntExact(every);
		this.tokenRows = new EmbeddingRows(r, "token_embd.weight", h);
		this.embNorm = BertEncoderHandler.vec(r, "token_embd_norm.weight", h);
		this.outNorm = BertEncoderHandler.vec(r, "output_norm.weight", h);
		this.layers = new Layer[cfg.layers()];
		for (int l = 0; l < cfg.layers(); l++) {
			String b = "blk." + l + ".";
			float[] attnNorm = l == 0 && !r.hasTensor(b + "attn_norm.weight") ? null
					: BertEncoderHandler.vec(r, b + "attn_norm.weight", h);
			layers[l] = new Layer(attnNorm, BertEncoderHandler.weight(r, b + "attn_qkv", h, 3 * h),
					BertEncoderHandler.weight(r, b + "attn_output", h, h), BertEncoderHandler.vec(r, b + "ffn_norm.weight", h),
					BertEncoderHandler.weight(r, b + "ffn_up", h, 2 * ff), BertEncoderHandler.weight(r, b + "ffn_down", ff, h));
		}
		log.info("modern-bert encoder: " + cfg.layers() + " layers, width " + h + ", " + cfg.heads() + " heads, context "
				+ cfg.contextLength() + ", global every " + pattern + " (rope base " + cfg.ropeBase() + "), local window +-"
				+ half + " (rope base " + localBase + "), vocab " + vocab);
	}

	/** Whether layer {@code l} attends globally: every {@code pattern}-th layer, the first included. */
	static boolean global(int l, int pattern) {
		return l % pattern == 0;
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
		for (int s = 0; s < chunk.size(); s++) {
			int[] ids = chunk.get(s);
			for (int i = 0; i < ids.length; i++) {
				float[] row = new float[h];
				tokenRows.addRow(ids[i], row);
				x[starts[s] + i] = Phi2TransformerHandler.layerNorm(row, embNorm, null, eps);
				positions[starts[s] + i] = i;
			}
		}
		for (int l = 0; l < layers.length; l++) {
			Layer ly = layers[l];
			float[][] in = ly.attnNorm == null ? x : norm(x, ly.attnNorm, eps);
			float[][] qkv = EncoderGemm.linear(ly.qkv, in, null);
			float[][] q = EncoderMath.columns(qkv, 0, h);
			float[][] k = EncoderMath.columns(qkv, h, h);
			float[][] v = EncoderMath.columns(qkv, 2 * h, h);
			boolean global = global(l, pattern);
			float base = global ? cfg.ropeBase() : localBase;
			EncoderMath.rope(q, positions, heads, hd, base, RopePairing.SPLIT_HALF);
			EncoderMath.rope(k, positions, heads, hd, base, RopePairing.SPLIT_HALF);
			float[][] a = global ? EncoderMath.attendSegments(q, k, v, starts, heads, hd)
					: EncoderWindowAttention.attendSegments(q, k, v, starts, heads, hd, half);
			add(x, EncoderGemm.linear(ly.o, a, null));
			float[][] ug = EncoderGemm.linear(ly.up, norm(x, ly.ffnNorm, eps), null);
			float[][] gated = new float[n][];
			CpuThreads.forEach(n, i -> {
				float[] row = ug[i], g = new float[ff];
				for (int c = 0; c < ff; c++)
					g[c] = GteEncoderHandler.gelu(row[c]) * row[ff + c];
				gated[i] = g;
			});
			add(x, EncoderGemm.linear(ly.down, gated, null));
		}
		return EncoderMath.split(norm(x, outNorm, eps), starts);
	}

	private static float[][] norm(float[][] x, float[] w, float eps) {
		float[][] out = new float[x.length][];
		CpuThreads.forEach(x.length, i -> out[i] = Phi2TransformerHandler.layerNorm(x[i], w, null, eps));
		return out;
	}

	private static void add(float[][] x, float[][] d) {
		CpuThreads.forEach(x.length, i -> {
			float[] row = x[i], di = d[i];
			for (int c = 0; c < row.length; c++)
				row[c] += di[c];
		});
	}
}
