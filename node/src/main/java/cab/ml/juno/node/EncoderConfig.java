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
 * The shape of a text encoder, read from the file's {@code <arch>.*} keys. Everything that decides what the
 * encoder computes comes from here, never from a flag.
 *
 * @param architecture  {@code bert} or {@code nomic-bert}
 * @param layers        {@code block_count}
 * @param width         {@code embedding_length}, the hidden and output size
 * @param heads         {@code attention.head_count}; divides {@code width}
 * @param feedForward   {@code feed_forward_length}
 * @param layerNormEps  {@code attention.layer_norm_epsilon}
 * @param contextLength {@code context_length}: the most tokens one input may have, {@code [CLS]} and
 *                      {@code [SEP]} included
 * @param pooling       {@code pooling_type}: 1 mean, 2 cls (the model's own pooling)
 * @param tokenTypes    {@code tokenizer.ggml.token_type_count}; every input uses type 0
 * @param ropeBase      {@code rope.freq_base} for {@code nomic-bert}; 0 for {@code bert} (learned positions)
 */
public record EncoderConfig(String architecture, int layers, int width, int heads, int feedForward,
		float layerNormEps, int contextLength, PoolingMode pooling, int tokenTypes, float ropeBase, float ropeScale) {

	public int headDim() {
		return width / heads;
	}

	/**
	 * @throws UnsupportedModelException naming the key when the file is not an encoder Juno can run: not a
	 *                                   verified encoder architecture, causal attention, a pooling type other
	 *                                   than mean or cls, a missing shape key, a head count that does not
	 *                                   divide the width, or a {@code nomic-bert} file without a RoPE base
	 */
	public static EncoderConfig from(GgufReader r) throws UnsupportedModelException {
		String arch = r.metaString("general.architecture");
		arch = arch == null ? "" : arch.toLowerCase().strip();
		if (!EncoderArchitectures.isEncoder(arch) && !(EncoderArchitectures.isRerankEncoder(arch) && RerankEncoder.isReranker(r)))
			throw new UnsupportedModelException(EncoderArchitectures.isRerankEncoder(arch)
					? "Encoder architecture '" + arch + "' is supported as a reranker only (the file has no "
							+ RerankEncoder.isRerankerTensor() + ")"
					: "Not an encoder architecture: '" + arch + "' (supported: bert, nomic-bert; new as a reranker)");
		String p = arch + ".";
		if (r.metaBool(p + "attention.causal", false))
			throw new UnsupportedModelException(p + "attention.causal is true: a causal encoder is not a "
					+ "bidirectional embedding model and is not supported");
		int layers = required(r, p + "block_count");
		int width = required(r, p + "embedding_length");
		int heads = required(r, p + "attention.head_count");
		int ff = required(r, p + "feed_forward_length");
		int ctx = required(r, p + "context_length");
		if (width % heads != 0)
			throw new UnsupportedModelException(p + "attention.head_count " + heads + " does not divide "
					+ p + "embedding_length " + width);
		float eps = r.metaFloat(p + "attention.layer_norm_epsilon", Float.NaN);
		if (!(eps > 0f))
			throw new UnsupportedModelException("Missing or invalid " + p + "attention.layer_norm_epsilon");
		long poolingType = r.metaLong(p + "pooling_type", -1);
		PoolingMode pooling;
		if (RerankEncoder.isReranker(r)) {
			// a cross-encoder's head reads the first token, whatever pooling the file names (often none)
			if (poolingType != -1 && poolingType != 0 && poolingType != 2 && poolingType != 4)
				throw new UnsupportedModelException(p + "pooling_type " + poolingType
						+ " on a reranker is not supported (absent, 0 none, 2 cls, 4 rank)");
			pooling = PoolingMode.CLS;
		} else {
			pooling = switch ((int) poolingType) {
			case 1 -> PoolingMode.MEAN;
			case 2 -> PoolingMode.CLS;
			default -> throw new UnsupportedModelException(p + "pooling_type " + poolingType
					+ " is not supported (1 mean, 2 cls)");
			};
		}
		int types = (int) r.metaLong("tokenizer.ggml.token_type_count", 2);
		if (types < 1)
			throw new UnsupportedModelException("tokenizer.ggml.token_type_count " + types + " is below 1");
		float rope = 0f, scale = 1f;
		if (arch.equals("nomic-bert") || arch.equals("new")) {
			rope = r.metaFloat(p + "rope.freq_base", Float.NaN);
			if (!(rope > 0f))
				throw new UnsupportedModelException("Missing or invalid " + p + "rope.freq_base");
			scale = ropeScale(r, p);
		}
		return new EncoderConfig(arch, layers, width, heads, ff, eps, ctx, pooling, types, rope, scale);
	}

	/**
	 * The linear RoPE factor (every angle divided by it): 1 when {@code rope.scaling.type} is absent or none;
	 * {@code rope.scaling.factor} when linear. Linear without a factor is refused: it is the declaration of the public
	 * gte-multilingual-reranker-base files, whose single base folds the published scaling in wrongly (scores off by
	 * about 2% of their range); Juno's model store serves a corrected file.
	 */
	private static float ropeScale(GgufReader r, String p) throws UnsupportedModelException {
		String type = r.metaString(p + "rope.scaling.type");
		if (type == null || type.equals("none"))
			return 1f;
		if (!type.equals("linear"))
			throw new UnsupportedModelException(p + "rope.scaling.type " + type + " is not supported on an encoder (linear)");
		float f = r.metaFloat(p + "rope.scaling.factor", Float.NaN);
		if (!(f > 0f))
			throw new UnsupportedModelException(p + "rope.scaling.type is linear but " + p + "rope.scaling.factor is "
					+ "missing: the file's rotary frequencies are not the model's (a known conversion defect); use the "
					+ "model store's corrected file (Chapter 3.11)");
		return f;
	}

	/**
	 * @throws UnsupportedModelException when the tensor is missing or its dimensions (GGUF order, innermost
	 *                                   first) differ from {@code dims}
	 */
	static void requireTensor(GgufReader r, String name, long... dims) throws UnsupportedModelException {
		if (!r.hasTensor(name))
			throw new UnsupportedModelException("Encoder tensor missing: " + name);
		long[] actual = r.tensorDims(name);
		if (!java.util.Arrays.equals(actual, dims))
			throw new UnsupportedModelException("Encoder tensor " + name + " has shape "
					+ java.util.Arrays.toString(actual) + ", the config needs " + java.util.Arrays.toString(dims));
	}

	private static int required(GgufReader r, String key) throws UnsupportedModelException {
		long v = r.metaLong(key, -1);
		if (v <= 0 || v > Integer.MAX_VALUE)
			throw new UnsupportedModelException("Missing or invalid " + key);
		return (int) v;
	}
}
