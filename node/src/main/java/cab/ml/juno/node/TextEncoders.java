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

/** Loads the {@link TextEncoder} for an encoder file ({@link ModelFileGate#isEncoder}). */
public final class TextEncoders {

	private TextEncoders() {
	}

	/** Every {@code general.architecture} value {@link #load} has an encoder for (read by the kit's coverage). */
	public static java.util.Set<String> supportedArchitectures() {
		return java.util.Collections.unmodifiableSet(new java.util.TreeSet<>(EncoderArchitectures.verified()));
	}

	/**
	 * @throws UnsupportedModelException when the file is not a supported encoder or its tensors do not match
	 *                                   its config (each refusal names the key or tensor)
	 */
	public static TextEncoder load(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			EncoderConfig cfg = EncoderConfig.from(r);
			if (RerankEncoder.isReranker(r))
				throw new UnsupportedModelException("This file is a reranker (it has " + RerankHead.OUTPUT
						+ "): it scores query/document pairs and does not produce embeddings");
			return switch (cfg.architecture()) {
			case "bert" -> new BertEncoderHandler(r, cfg);
			case "nomic-bert" -> new NomicBertEncoderHandler(r, cfg);
			default -> throw new UnsupportedModelException("No encoder for architecture '" + cfg.architecture() + "'");
			};
		}
	}
}
