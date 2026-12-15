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
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * The classification head of a cross-encoder whose GGUF lost the model's pooler (the public JinaBERT v1 reranker
 * files): the pooler is read from the published weights beside the file, the classifier from the file.
 * <pre>
 * p = tanh(Wp x[0] + bp)        (bert.pooler.dense, from &lt;file&gt;.safetensors)
 * score = wo . p + bo           (the file's classifier: one output)
 * </pre>
 * The companion is the model's published {@code model.safetensors}, saved as {@code <file name>.safetensors} beside
 * the GGUF (Juno's model store does this). It must be the same model: its {@code classifier.weight} has to equal the
 * file's classifier, value for value (after rounding to the file's 16-bit type, when the file holds it so). Immutable after load.
 */
final class PooledRerankHead {

	static final String POOLER = "bert.pooler.dense";

	private final int width;
	private final EncoderWeight pooler;
	private final float[] poolerBias, out;
	private final float outBias;

	/**
	 * @param out the file's classifier ({@code cls} for JinaBERT): {@code <out>.weight} {@code [width]}, {@code <out>.bias}
	 * @throws UnsupportedModelException naming the companion path when it is missing, lacks the pooler, or belongs to
	 *                                   another model
	 */
	PooledRerankHead(GgufReader r, Path gguf, int width, String out) throws IOException {
		this.width = width;
		EncoderConfig.requireTensor(r, out + ".weight", width, 1);
		EncoderConfig.requireTensor(r, out + ".bias", 1);
		this.out = r.tensor(out + ".weight");
		this.outBias = r.tensor(out + ".bias")[0];
		Path companion = companion(gguf);
		if (!Files.isRegularFile(companion))
			throw new UnsupportedModelException(gguf.getFileName() + " has no pooler (" + POOLER
					+ "), which the model scores with; Juno reads it from the model's published model.safetensors saved as "
					+ companion + " (Juno's model store downloads it beside the file; Chapter 5.6)");
		SafeTensorsFile st = SafeTensorsFile.open(companion);
		for (String t : new String[] { POOLER + ".weight", POOLER + ".bias", "classifier.weight" })
			if (!st.has(t))
				throw new UnsupportedModelException(companion + " has no " + t + ": not this model's published weights");
		float[] cw = st.floats("classifier.weight");
		if (cw.length != width)
			throw new UnsupportedModelException(companion + ": classifier.weight has " + cw.length + " values, the file "
					+ width + ": another model's weights");
		for (int i = 0; i < width; i++)
			if (!sameValue(cw[i], this.out[i]))
				throw new UnsupportedModelException(companion + ": classifier.weight differs from " + gguf.getFileName()
						+ "'s " + out + ".weight at " + i + ": another model's weights");
		float[] pw = st.floats(POOLER + ".weight"), pb = st.floats(POOLER + ".bias");
		if (pw.length != width * width || pb.length != width)
			throw new UnsupportedModelException(companion + ": " + POOLER + " is not " + width + " x " + width);
		this.pooler = new EncoderWeight(pw, width, width); // torch Linear: [out][in], row-major
		this.poolerBias = pb;
	}

	/** Equal, or equal once the published value is rounded to the file's 16-bit type (F16 or BF16). */
	static boolean sameValue(float published, float file) {
		return Float.compare(published, file) == 0
				|| Float.compare(Float.float16ToFloat(Float.floatToFloat16(published)), file) == 0
				|| Float.compare(Float.intBitsToFloat(Float.floatToIntBits(published) + 0x7FFF
						+ ((Float.floatToIntBits(published) >>> 16) & 1) & 0xFFFF0000), file) == 0;
	}

	/** {@code <name without .gguf>.safetensors} in the GGUF's folder. */
	static Path companion(Path gguf) {
		String name = gguf.getFileName().toString();
		String stem = name.toLowerCase(java.util.Locale.ROOT).endsWith(".gguf") ? name.substring(0, name.length() - 5) : name;
		return gguf.resolveSibling(stem + ".safetensors");
	}

	/** One score per first-token state ({@code [n][width]}). */
	float[] scores(float[][] first) {
		float[][] p = EncoderGemm.linear(pooler, first, poolerBias);
		float[] s = new float[p.length];
		for (int n = 0; n < p.length; n++) {
			double acc = 0;
			for (int i = 0; i < width; i++)
				acc += (double) out[i] * Math.tanh(p[n][i]);
			s[n] = (float) (acc + outBias);
		}
		return s;
	}
}
