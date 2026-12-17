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

/**
 * The classification head of a ModernBERT cross-encoder: one relevance score from the mean of every token's final
 * state (the model's {@code classifier_pooling} mean).
 * <pre>
 * m = mean_i x[i]
 * c = LayerNorm(gelu(Wc m + bc))      (cls.weight, cls.bias if present, cls.norm.weight; exact GELU, no norm bias)
 * score = wo . c + bo                 (cls.output: one output)
 * </pre>
 * The score is the raw logit; no sigmoid. Immutable after load.
 */
final class ModernBertRerankHead {

	private final int width;
	private final float eps;
	private final EncoderWeight dense;
	private final float[] denseBias, norm, out;
	private final float outBias;

	/**
	 * @throws UnsupportedModelException naming the tensor when one is missing or its shape does not match the width
	 */
	ModernBertRerankHead(GgufReader r, int width, float eps) throws IOException {
		this.width = width;
		this.eps = eps;
		this.dense = BertEncoderHandler.weight(r, "cls", width, width);
		this.denseBias = r.hasTensor("cls.bias") ? BertEncoderHandler.vec(r, "cls.bias", width) : null;
		this.norm = BertEncoderHandler.vec(r, "cls.norm.weight", width);
		EncoderConfig.requireTensor(r, RerankHead.OUTPUT, width, 1);
		EncoderConfig.requireTensor(r, "cls.output.bias", 1);
		this.out = r.tensor(RerankHead.OUTPUT);
		this.outBias = r.tensor("cls.output.bias")[0];
	}

	/** One score per input's final states ({@code [tokens][width]} each). */
	float[] scores(List<float[][]> states) {
		float[][] means = new float[states.size()][width];
		for (int n = 0; n < means.length; n++) {
			float[][] s = states.get(n);
			double[] acc = new double[width];
			for (float[] row : s)
				for (int i = 0; i < width; i++)
					acc[i] += row[i];
			for (int i = 0; i < width; i++)
				means[n][i] = (float) (acc[i] / s.length);
		}
		float[][] c = EncoderGemm.linear(dense, means, denseBias);
		float[] scores = new float[c.length];
		for (int n = 0; n < c.length; n++) {
			float[] row = c[n];
			for (int i = 0; i < width; i++)
				row[i] = GteEncoderHandler.gelu(row[i]);
			float[] z = Phi2TransformerHandler.layerNorm(row, norm, null, eps);
			double acc = 0;
			for (int i = 0; i < width; i++)
				acc += (double) out[i] * z[i];
			scores[n] = (float) (acc + outBias);
		}
		return scores;
	}
}
