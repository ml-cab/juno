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

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.sampler.GrammarSession;

/**
 * The reasoning channel of one reply: which generated pieces are reasoning and which are the answer, told apart by the
 * ids of the {@code <think>} and {@code </think>} pieces (they decode to nothing, so text cannot tell).
 */
@DisplayName("ReasoningChannel: reasoning apart from the answer")
class ReasoningChannelTest {

	private static final int OPEN = 10, CLOSE = 11, NL = 12, BOS = 1, OTHER = 30;

	/** Records what reaches the consumer, marked R (reasoning) or C (answer). */
	private static final class Recorder implements TokenConsumer {
		final List<String> seen = new ArrayList<>();

		@Override
		public void onToken(String piece, int tokenId, int position) {
			seen.add("C:" + piece);
		}

		@Override
		public void onReasoning(String piece, int tokenId, int position) {
			seen.add("R:" + piece);
		}
	}

	/** Feeds one token as the loop does: a piece the channel does not take goes on as answer text. */
	private static void feed(ReasoningChannel ch, Recorder r, int id, String piece) {
		if (!ch.route(id, piece, 0, r) && !piece.isEmpty())
			r.onToken(piece, id, 0);
	}

	@Test
	@DisplayName("a prompt that ends inside <think> opens the reply in reasoning; the tags are never sent")
	void opensInsideReasoning() {
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE }, new int[] { BOS, OTHER, OPEN, NL },
				id -> id == NL ? "\n" : "x");
		Recorder r = new Recorder();
		feed(ch, r, 40, "Let me");
		feed(ch, r, 41, " think.");
		feed(ch, r, CLOSE, "");
		feed(ch, r, 42, "\n\nThe answer");
		assertThat(r.seen).containsExactly("R:Let me", "R: think.", "C:\n\nThe answer");
		assertThat(ch.reasoning()).isEqualTo("Let me think.");
	}

	@Test
	@DisplayName("a reply that writes <think> itself, before any answer text, opens reasoning there")
	void writesTheOpeningTagItself() {
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE }, new int[] { BOS, OTHER },
				id -> "x");
		Recorder r = new Recorder();
		feed(ch, r, OPEN, "");
		feed(ch, r, 40, "hmm");
		feed(ch, r, CLOSE, "");
		feed(ch, r, 42, "Hi");
		assertThat(r.seen).containsExactly("R:hmm", "C:Hi");
	}

	@Test
	@DisplayName("no closing tag before the end: everything is reasoning, the answer is empty")
	void noClosingTag() {
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE }, new int[] { OTHER, OPEN, NL },
				id -> id == NL ? "\n" : "x");
		Recorder r = new Recorder();
		feed(ch, r, 40, "still");
		feed(ch, r, 41, " going");
		assertThat(r.seen).containsExactly("R:still", "R: going");
		assertThat(ch.inReasoning()).isTrue();
	}

	@Test
	@DisplayName("after the answer starts, an opening tag does not reopen reasoning")
	void noReopeningAfterTheAnswer() {
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE }, new int[] { OTHER }, id -> "x");
		Recorder r = new Recorder();
		feed(ch, r, 42, "Code: ");
		feed(ch, r, OPEN, "");
		feed(ch, r, 43, "<think> as text");
		assertThat(r.seen).containsExactly("C:Code: ", "C:<think> as text");
		assertThat(ch.reasoning()).isEmpty();
	}

	@Test
	@DisplayName("a prompt that ends with a closed empty block (Qwen3, thinking off) opens the reply as the answer")
	void closedEmptyBlockIsNotReasoning() {
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE },
				new int[] { OTHER, OPEN, NL, NL, CLOSE, NL, NL }, id -> id == NL ? "\n" : "x");
		assertThat(ch.inReasoning()).isFalse();
	}

	@Test
	@DisplayName("a vocabulary without both tags takes nothing: every piece is answer text")
	void vocabularyWithoutTags() {
		ReasoningChannel ch = ReasoningChannel.of(new int[0], new int[] { OTHER, OPEN }, id -> "x");
		Recorder r = new Recorder();
		feed(ch, r, OPEN, "<think>");
		feed(ch, r, 40, "a");
		assertThat(r.seen).containsExactly("C:<think>", "C:a");
		assertThat(ch.inReasoning()).isFalse();
	}

	@Test
	@DisplayName("a grammar applies only once the reply is past </think>")
	void grammarWaitsForTheAnswer() {
		GrammarSession g = GrammarBinding.open(new cab.ml.juno.tokenizer.SimpleTokenizer(),
				cab.ml.juno.sampler.SamplingParams.defaults()
						.withGrammar(cab.ml.juno.sampler.GbnfGrammar.parse("root ::= \"a\"")));
		ReasoningChannel ch = ReasoningChannel.of(new int[] { OPEN, CLOSE }, new int[] { OTHER, OPEN, NL },
				id -> id == NL ? "\n" : "x");
		Recorder r = new Recorder();
		assertThat(ch.gate(g)).isNull();
		feed(ch, r, CLOSE, "");
		assertThat(ch.gate(g)).isSameAs(g);
		assertThat(ReasoningChannel.NONE.gate(g)).isSameAs(g);
	}
}
