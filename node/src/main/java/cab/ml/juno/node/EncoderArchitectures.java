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

import java.util.Set;

/**
 * The {@code general.architecture} values Juno runs as text encoders (embedding models): bidirectional,
 * post-norm BERT blocks that read a whole text at once and return one state per token. They never become a
 * {@link ForwardPassHandler}: they generate no tokens and keep no KV cache.
 *
 * <p>{@code bert} (learned positions, separate Q/K/V with biases, GELU feed-forward) and {@code nomic-bert}
 * (RoPE, fused Q/K/V, SiLU-gated feed-forward) were checked against real files. Other encoder families
 * ({@code nomic-bert-moe}) computes something else and are refused by the architecture gate like
 * any unknown value; {@code new}, {@code modern-bert} and {@code jina-bert-v2} are checked as rerankers only.
 */
final class EncoderArchitectures {

	private static final Set<String> VERIFIED = Set.of("bert", "nomic-bert");

	/**
	 * Encoders checked as rerankers only (a file with a classification head): {@code new} (GTE) and
	 * {@code modern-bert} (ModernBERT). Their embedding models are not checked and stay refused.
	 */
	private static final Set<String> RERANK_ONLY = Set.of("new", "modern-bert", "jina-bert-v2");

	private EncoderArchitectures() {
	}

	/** Whether {@code architecture} (already lower-cased and stripped) is a verified encoder. */
	static boolean isEncoder(String architecture) {
		return VERIFIED.contains(architecture);
	}

	/** Whether {@code architecture} is an encoder Juno runs as a reranker (verified, or checked as a reranker only). */
	static boolean isRerankEncoder(String architecture) {
		return VERIFIED.contains(architecture) || RERANK_ONLY.contains(architecture);
	}

	static Set<String> verified() {
		return VERIFIED;
	}

	static Set<String> rerankOnly() {
		return RERANK_ONLY;
	}
}
