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

package cab.ml.juno.coordinator;

import java.util.function.IntFunction;

import cab.ml.juno.sampler.GrammarSession;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Keeps a reply's reasoning apart from its answer: the text between {@code <think>} and {@code </think>} goes to
 * {@link TokenConsumer#onReasoning} and to {@link #reasoning()}, never to the answer.
 *
 * <p>
 * Two states, REASONING and ANSWER. The tags are told apart by token id, not by text: a vocabulary that has them holds
 * each as one piece, and that piece decodes to nothing. A reply starts in REASONING when the prompt ends inside an open
 * {@code <think>} (its last piece that is not white space is the opening tag: the current DeepSeek-R1 template), and in
 * ANSWER otherwise; an opening tag before any answer text then opens REASONING (the earlier R1 template, whose reply
 * writes the tag itself). {@code </think>} ends REASONING for good: an opening tag after it is dropped and does not
 * reopen it, and {@code <think>} written as text in an answer is text. Neither tag is ever sent.
 *
 * <p>
 * The generation loop asks {@link #route} about every accepted token before the end-marker and stop-string filters:
 * a reasoning piece goes straight to the consumer, so those filters see only the answer and the answer text they keep
 * is the reply's content. Stops by token id (EOS, turn markers, stop tokens) still end a reply in either state. A
 * grammar constrains only the answer ({@link #gate}): while the reply reasons, the sampler gets none.
 *
 * <p>
 * One instance per reply; not thread-safe.
 */
final class ReasoningChannel {

	/** The channel of a vocabulary without both tags: takes nothing, and the grammar always applies. */
	static final ReasoningChannel NONE = new ReasoningChannel(-1, -1, false);

	private final int openId;
	private final int closeId;
	private final StringBuilder reasoning = new StringBuilder();
	private boolean inReasoning;
	private boolean closed;
	private boolean answerStarted;

	private ReasoningChannel(int openId, int closeId, boolean inReasoning) {
		this.openId = openId;
		this.closeId = closeId;
		this.inReasoning = inReasoning;
	}

	/** The channel of a reply to {@code promptIds}, for {@code tokenizer}'s reasoning tags. */
	static ReasoningChannel of(Tokenizer tokenizer, int[] promptIds) {
		return of(tokenizer.reasoningTagIds(), promptIds, tokenizer::decodeToken);
	}

	/**
	 * @param tagIds    the ids of {@code <think>} and {@code </think>}, or an empty array when the vocabulary lacks one
	 * @param promptIds the prompt as encoded
	 * @param decode    one id's text, to skip white space at the end of the prompt
	 */
	static ReasoningChannel of(int[] tagIds, int[] promptIds, IntFunction<String> decode) {
		if (tagIds == null || tagIds.length != 2 || tagIds[0] < 0 || tagIds[1] < 0)
			return NONE;
		return new ReasoningChannel(tagIds[0], tagIds[1], endsInsideOpenTag(tagIds[0], promptIds, decode));
	}

	/**
	 * The prompt a constrained reply starts from: {@code promptIds} with the opening tag appended when the request has a
	 * grammar, the vocabulary has both tags and the prompt does not already end inside {@code <think>}. Without it the
	 * grammar would apply from the first token and mask the opening tag away, and a model whose template ends at the
	 * assistant piece (the earlier DeepSeek-R1 template) could never reason; the current template appends the same tag
	 * to every prompt. Any other prompt is returned as it is.
	 */
	static int[] openForGrammar(Tokenizer tokenizer, int[] promptIds, boolean hasGrammar) {
		int[] tags = tokenizer.reasoningTagIds();
		if (!hasGrammar || tags == null || tags.length != 2 || tags[0] < 0 || tags[1] < 0
				|| endsInsideOpenTag(tags[0], promptIds, tokenizer::decodeToken))
			return promptIds;
		int[] opened = java.util.Arrays.copyOf(promptIds, promptIds.length + 1);
		opened[promptIds.length] = tags[0];
		return opened;
	}

	private static boolean endsInsideOpenTag(int openId, int[] promptIds, IntFunction<String> decode) {
		for (int i = promptIds.length - 1; i >= 0; i--) {
			if (promptIds[i] == openId)
				return true;
			String text = decode.apply(promptIds[i]);
			if (text == null || !text.isBlank())
				return false;
		}
		return false;
	}

	/**
	 * Takes a token that belongs to the reasoning: a tag (dropped) or a piece while reasoning (sent to
	 * {@code consumer.onReasoning}). Returns {@code false} for an answer piece, which the caller sends on as before.
	 */
	boolean route(int tokenId, String piece, int position, TokenConsumer consumer) {
		if (this == NONE)
			return false;
		if (tokenId == openId) {
			if (!closed && !answerStarted)
				inReasoning = true;
			return true;
		}
		if (tokenId == closeId) {
			if (inReasoning) {
				inReasoning = false;
				closed = true;
			}
			return true;
		}
		if (inReasoning) {
			if (!piece.isEmpty()) {
				reasoning.append(piece);
				consumer.onReasoning(piece, tokenId, position);
			}
			return true;
		}
		if (!piece.isBlank())
			answerStarted = true;
		return false;
	}

	/** {@code grammar} once the reply is past its reasoning; {@code null} while it reasons. */
	GrammarSession gate(GrammarSession grammar) {
		return inReasoning ? null : grammar;
	}

	/** Whether the reply is inside its reasoning now. */
	boolean inReasoning() {
		return inReasoning;
	}

	/** The reasoning text so far, without its tags; empty when there was none. */
	String reasoning() {
		return reasoning.toString();
	}
}
