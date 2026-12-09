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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * WordPiece rules on a small synthetic vocabulary: the cleanup, the split, the greedy longest match with the
 * word-start marker, and the whole-word unknown fallback.
 */
@DisplayName("WordPieceTokenizer")
class WordPieceTokenizerTest {

	private static final String W = "▁";

	/** Index = id. Word-start pieces carry the marker; continuations are bare. */
	private static final List<String> VOCAB = List.of("[PAD]", "[UNK]", "[CLS]", "[SEP]", //
			W + "hello", W + "world", W + ",", W + "!", W + "+", W + "cafe", W + "play", W + "p", "ing", "in", "g",
			W + "東", W + "京", W + "a", W + "b", W + "Hello", W + "café", "s", W + "a€b", "x");

	private static WordPieceTokenizer uncased() {
		return new WordPieceTokenizer(VOCAB.toArray(String[]::new), 2, 3, 1, 0, true, true);
	}

	private static int id(String piece) {
		int i = VOCAB.indexOf(piece);
		if (i < 0)
			throw new IllegalArgumentException(piece);
		return i;
	}

	private static int[] ids(String... pieces) {
		List<Integer> out = new ArrayList<>();
		out.add(2);
		for (String p : pieces)
			out.add(id(p));
		out.add(3);
		return out.stream().mapToInt(Integer::intValue).toArray();
	}

	@Test
	@DisplayName("punctuation is a word of its own, and every word starts with the marker piece")
	void punctuationSplits() {
		assertThat(uncased().encode("Hello, world!")).containsExactly(ids(W + "hello", W + ",", W + "world", W + "!"));
	}

	@Test
	@DisplayName("greedy longest match: the first piece carries the marker, later pieces are bare")
	void greedyLongestMatch() {
		assertThat(uncased().encode("playing")).containsExactly(ids(W + "play", "ing"));
		assertThat(uncased().encode("pings")).containsExactly(ids(W + "p", "ing", "s"));
	}

	@Test
	@DisplayName("a word with any uncovered position becomes one unknown token, not a partial match")
	void unknownWholeWord() {
		assertThat(uncased().encode("playz hello")).containsExactly(ids("[UNK]", W + "hello"));
	}

	@Test
	@DisplayName("uncased: lower-cases and strips accents")
	void uncasedNormalizes() {
		assertThat(uncased().encode("CAFÉ")).containsExactly(ids(W + "cafe"));
	}

	@Test
	@DisplayName("cased: keeps case and accents")
	void casedKeeps() {
		WordPieceTokenizer cased = new WordPieceTokenizer(VOCAB.toArray(String[]::new), 2, 3, 1, 0, false, false);
		assertThat(cased.encode("Hello café")).containsExactly(ids(W + "Hello", W + "café"));
	}

	@Test
	@DisplayName("every CJK ideograph is a word of its own")
	void cjkSplits() {
		assertThat(uncased().encode("東京")).containsExactly(ids(W + "東", W + "京"));
	}

	@Test
	@DisplayName("ASCII symbols split; symbols above 0x7F stay inside the word")
	void symbolSplitOnlyBelow0x7F() {
		assertThat(uncased().encode("a+b")).containsExactly(ids(W + "a", W + "+", W + "b"));
		assertThat(uncased().encode("a€b")).containsExactly(ids(W + "a€b"));
	}

	@Test
	@DisplayName("Unicode whitespace separates words; control characters are dropped")
	void whitespaceAndControls() {
		assertThat(uncased().encode("a　b hello​world\u0007"))
				.containsExactly(ids(W + "a", W + "b", "[UNK]")); // U+200B is a format char: "helloworld"
		assertThat(uncased().encode("hel\u0000lo")).containsExactly(ids(W + "hello"));
	}

	@Test
	@DisplayName("empty or blank text is [CLS] [SEP]")
	void emptyText() {
		assertThat(uncased().encode("")).containsExactly(2, 3);
		assertThat(uncased().encode(" \t\n")).containsExactly(2, 3);
	}

	@Test
	@DisplayName("decode joins word-start pieces with a space and drops special tokens")
	void decode() {
		WordPieceTokenizer t = uncased();
		assertThat(t.decode(t.encode("Hello, playing"))).isEqualTo("hello , playing");
	}

	@Test
	@DisplayName("special ids must be inside the vocabulary")
	void refusesBadSpecialIds() {
		assertThatThrownBy(() -> new WordPieceTokenizer(VOCAB.toArray(String[]::new), 2, 999, 1, 0, true, true))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("999");
	}
}
