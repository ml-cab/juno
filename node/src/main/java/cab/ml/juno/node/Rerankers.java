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
import java.nio.file.Path;

/**
 * Which files are rerankers, of either kind: an encoder with a classification head ({@link RerankEncoder}) or a
 * decoder reranker ({@link DecoderRerankScorer}). Every entry point asks here, so a decoder reranker is never loaded
 * as a chat model.
 */
public final class Rerankers {

	private Rerankers() {
	}

	/** The encoder architectures Juno loads as rerankers only, never as embedding models (read by the kit's coverage). */
	public static java.util.Set<String> rerankOnlyArchitectures() {
		return java.util.Collections.unmodifiableSet(new java.util.TreeSet<>(EncoderArchitectures.rerankOnly()));
	}

	/** Whether the file is a reranker of either kind. */
	public static boolean isReranker(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			return isReranker(r);
		}
	}

	static boolean isReranker(GgufReader r) {
		return isEncoderReranker(r) || DecoderRerankScorer.isReranker(r);
	}

	/** An encoder reranker: a supported encoder architecture with a classification head. */
	static boolean isEncoderReranker(GgufReader r) {
		String arch = r.metaString("general.architecture");
		return arch != null && EncoderArchitectures.isRerankEncoder(arch.toLowerCase().strip()) && RerankEncoder.isReranker(r);
	}

	/**
	 * The file's scorer: {@link RerankEncoder} for an encoder reranker, {@link DecoderRerankScorer} for a decoder one.
	 *
	 * @throws UnsupportedModelException when the file is no reranker this release runs
	 */
	public static PairScorer load(Path modelPath) throws IOException {
		boolean decoder;
		try (GgufReader r = GgufReader.open(modelPath)) {
			if (!isReranker(r))
				throw new UnsupportedModelException("Not a reranker: " + modelPath.getFileName()
						+ " is neither an encoder with " + RerankHead.OUTPUT + " nor a qwen3 decoder with rank pooling");
			decoder = DecoderRerankScorer.isReranker(r);
		}
		return decoder ? DecoderRerankScorer.load(modelPath) : RerankEncoder.load(modelPath);
	}
}
