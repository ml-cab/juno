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
package cab.ml.juno.tokenizer;

/**
 * Core tokenizer contract.
 *
 * Called twice per generated token: 1. encode() — once at request start,
 * converts full prompt to token IDs 2. decodeToken() — once per output token,
 * for real-time streaming to client
 *
 * Implementations must be thread-safe — one instance shared across all
 * requests.
 */
public interface Tokenizer {

	/**
	 * Encode text into token IDs. Prepends BOS token if the model requires it.
	 */
	int[] encode(String text);

	/**
	 * Decode a full sequence of token IDs back to text.
	 */
	String decode(int[] tokenIds);

	/**
	 * Decode a single token ID to its text piece. Used for real-time streaming —
	 * called once per generated token. May return empty string for special tokens
	 * (BOS, EOS, padding).
	 *
	 * <p>
	 * For GPT-2 BPE models (Qwen, Llama 3+), prefer {@link #openStreamContext()}
	 * which buffers bytes across tokens for correct UTF-8 streaming.
	 */
	String decodeToken(int tokenId);

	/**
	 * Per-generation streaming decode state. Call {@link StreamContext#append(int)}
	 * once per generated token; call {@link StreamContext#flush()} at end of
	 * generation to emit any trailing bytes.
	 */
	default StreamContext openStreamContext() {
		return tokenId -> decodeToken(tokenId);
	}

	/** Incremental decode session — not thread-safe; one instance per generation. */
	@FunctionalInterface
	interface StreamContext {
		String append(int tokenId);

		default String flush() {
			return "";
		}
	}

	/**
	 * Vocabulary ids that end an assistant turn — the model's turn-end markers and
	 * the turn-opening role headers of its chat template (see
	 * {@link ChatTurnMarkers}). Generation stops on any of them.
	 *
	 * <p>
	 * These are checked by id because a role header is usually a control token,
	 * and {@link #decodeToken} renders a control token as the empty string: it is
	 * prompt scaffolding, not content. A filter watching the decoded text would
	 * never see it, and generation would run on to the token limit.
	 *
	 * <p>
	 * The default is empty, for tokenizers that do not know their vocabulary's
	 * special pieces.
	 */
	default int[] chatTurnTokenIds() {
		return new int[0];
	}

	/**
	 * The ids of the {@code <think>} and {@code </think>} pieces, in that order, when the vocabulary holds both as one
	 * piece each (DeepSeek-R1, Qwen3); an empty array otherwise. Generation keeps the text between them apart from the
	 * answer.
	 */
	default int[] reasoningTagIds() {
		return new int[0];
	}

	/** Beginning-of-sequence token ID. */
	int bosTokenId();

	/** End-of-sequence token ID. */
	int eosTokenId();

	/** Padding token ID. */
	int padTokenId();

	/** Full vocabulary size. */
	int vocabSize();

	/** Model family identifier e.g. "llama3", "mistral", "gemma". */
	String modelType();

	/** Whether this tokenizer has been loaded and is ready for use. */
	boolean isReady();
}
