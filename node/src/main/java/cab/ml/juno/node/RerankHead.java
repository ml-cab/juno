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

/**
 * The classification head of a cross-encoder: one relevance score from the first token's final state.
 * <pre>
 * c = tanh(Wc x[0] + bc)        (when the file has cls.weight; else c = x[0])
 * score = wo . c + bo           (cls.output: one output)
 * </pre>
 * The score is the raw logit, as the model was trained; no sigmoid. Immutable after load.
 */
final class RerankHead {

	/** The tensor that marks a file as a cross-encoder. */
	static final String OUTPUT = "cls.output.weight";

	private final int width;
	private final EncoderWeight dense;
	private final float[] denseBias;
	private final float[] out;
	private final float outBias;

	/**
	 * @throws UnsupportedModelException naming the tensor when the head is missing, has more than one output, or
	 *                                   its shapes do not match the width
	 */
	RerankHead(GgufReader r, int width) throws IOException {
		this.width = width;
		if (!r.hasTensor(OUTPUT))
			throw new UnsupportedModelException("Reranker tensor missing: " + OUTPUT);
		long[] od = r.tensorDims(OUTPUT);
		if (od[0] != width || (od.length == 2 && od[1] != 1) || od.length > 2)
			throw new UnsupportedModelException("Reranker tensor " + OUTPUT + " has shape " + java.util.Arrays.toString(od)
					+ "; one output over width " + width + " is supported");
		EncoderConfig.requireTensor(r, "cls.output.bias", 1);
		this.out = r.tensor(OUTPUT);
		this.outBias = r.tensor("cls.output.bias")[0];
		if (r.hasTensor("cls.weight")) {
			this.dense = BertEncoderHandler.weight(r, "cls", width, width);
			this.denseBias = BertEncoderHandler.vec(r, "cls.bias", width);
		} else {
			this.dense = null;
			this.denseBias = null;
		}
	}

	/** One score per first-token state ({@code [n][width]}). */
	float[] scores(float[][] first) {
		float[][] c = first;
		if (dense != null) {
			c = EncoderGemm.linear(dense, first, denseBias);
			for (float[] row : c)
				for (int i = 0; i < width; i++)
					row[i] = (float) Math.tanh(row[i]);
		}
		float[] s = new float[c.length];
		for (int n = 0; n < c.length; n++) {
			double acc = 0;
			for (int i = 0; i < width; i++)
				acc += (double) out[i] * c[n][i];
			s[n] = (float) (acc + outBias);
		}
		return s;
	}
}
