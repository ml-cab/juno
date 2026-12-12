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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("UnigramTokenizer")
class UnigramTokenizerTest {

	// ids:                     0      1        2       3        4     5     6    7      8    9     10
	static final String[] PIECES = { "<s>", "<pad>", "</s>", "<unk>", "▁", "▁a", "b", "▁ab", "a", "bb", "<x>" };
	static final float[] SCORES = { 0, 0, 0, 0, -2f, -1f, -3f, -2.5f, -4f, -1.5f, 0 };
	static final int[] TYPES = { 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 4 };

	static UnigramTokenizer tokenizer(byte[] charsmap, boolean addSpacePrefix, boolean removeExtraWhitespaces) {
		return new UnigramTokenizer(PIECES, SCORES, TYPES, charsmap, 0, 2, 2, 3, 1, true, true, addSpacePrefix,
				removeExtraWhitespaces);
	}

	static UnigramTokenizer merging() {
		return tokenizer(null, true, true);
	}

	@Test
	@DisplayName("takes the best-scoring path, not the longest piece")
	void viterbiBestPath() {
		assertThat(merging().tokenize("ab")).containsExactly(7); // ▁ab -2.5 beats ▁a + b -4
		assertThat(merging().tokenize("abb")).containsExactly(5, 9); // ▁a + bb -2.5 beats ▁ab + b -5.5
	}

	@Test
	@DisplayName("a code point no piece covers is the unknown token, and a run of them is one")
	void unknownCodePointsMerge() {
		assertThat(merging().tokenize("a zz")).containsExactly(5, 4, 3);
		assertThat(merging().tokenize("a zéz")).containsExactly(5, 4, 3);
	}

	@Test
	@DisplayName("with whitespace merging, every run of non-spaces gets one word-start marker")
	void mergingWhitespace() {
		assertThat(merging().tokenize("  a   b ")).containsExactly(5, 4, 6);
		assertThat(new String(merging().normalize("  a   b ".getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))
				.isEqualTo("▁a▁b");
	}

	@Test
	@DisplayName("without merging, spaces are kept and the space prefix goes before the first run only")
	void keepingWhitespace() {
		UnigramTokenizer t = tokenizer(null, true, false);
		assertThat(new String(t.normalize(" a  b".getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))
				.isEqualTo("▁▁a▁▁b");
		UnigramTokenizer noPrefix = tokenizer(null, false, false);
		assertThat(new String(noPrefix.normalize("a b".getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))
				.isEqualTo("a▁b");
	}

	@Test
	@DisplayName("a user-defined piece is kept whole and scores 0")
	void userDefinedPiece() {
		assertThat(merging().tokenize("<x>a")).containsExactly(4, 10, 8);
	}

	@Test
	@DisplayName("an invalid UTF-8 byte becomes U+FFFD")
	void invalidByte() {
		byte[] out = merging().normalize(new byte[] { 'a', (byte) 0xFF });
		assertThat(new String(out, StandardCharsets.UTF_8)).isEqualTo("▁a�");
	}

	@Test
	@DisplayName("encode adds BOS and EOS; an empty text is BOS EOS")
	void encodeAddsSpecials() {
		assertThat(merging().encode("ab")).containsExactly(0, 7, 2);
		assertThat(merging().encode("")).containsExactly(0, 2);
	}

	@Test
	@DisplayName("a pair is BOS q EOS SEP d EOS, each side normalized on its own")
	void pairForm() {
		assertThat(merging().encodePair("a", "b")).containsExactly(0, 5, 2, 2, 4, 6, 2);
		assertThat(merging().encodePair("", "a")).containsExactly(0, 2, 2, 5, 2);
	}

	@Test
	@DisplayName("the charsmap replaces the longest matching prefix")
	void charsmapReplaces() {
		// one entry: "A" -> "a"; root BASE 1, child 1 ^ 'A' = 64 (LCHECK 'A', LEAF, BASE 1), value node 64 ^ 1 = 65;
		// 256 nodes so every first byte lands inside the array, as in a real map; the rest have LCHECK 0
		int[] nodes = new int[256];
		nodes[0] = 1 << 10;
		nodes[64] = (1 << 10) | (1 << 8) | 'A';
		nodes[65] = (1 << 31); // replacement offset 0
		byte[] repl = { 'a', 0 };
		ByteBuffer b = ByteBuffer.allocate(4 + nodes.length * 4 + repl.length).order(ByteOrder.LITTLE_ENDIAN);
		b.putInt(nodes.length * 4);
		for (int n : nodes)
			b.putInt(n);
		b.put(repl);
		UnigramTokenizer t = tokenizer(b.array(), true, true);
		assertThat(new String(t.normalize("AbA".getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))
				.isEqualTo("▁aba");
		assertThat(t.tokenize("Abb")).containsExactly(5, 9);
	}

	@Test
	@DisplayName("a special id outside the vocabulary or tables of different lengths are refused")
	void refusesBadTables() {
		assertThatThrownBy(() -> new UnigramTokenizer(PIECES, SCORES, TYPES, null, 0, 2, 2, 99, 1, true, true, true,
				true)).isInstanceOf(IllegalArgumentException.class).hasMessageContaining("99");
		assertThatThrownBy(() -> new UnigramTokenizer(PIECES, new float[3], TYPES, null, 0, 2, 2, 3, 1, true, true,
				true, true)).isInstanceOf(IllegalArgumentException.class).hasMessageContaining("3 scores");
	}

	@Test
	@DisplayName("decode turns word-start markers into spaces and drops control tokens")
	void decode() {
		assertThat(merging().decode(new int[] { 0, 5, 4, 6, 2 })).isEqualTo("a b");
	}
}
