package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Special pieces are cut out of a text in one pass")
class SpecialPiecesTest {

	@Test
	@DisplayName("the leftmost piece first, the longest of those that start there")
	void leftmostThenLongest() {
		SpecialPieces pieces = new SpecialPieces(List.of("<|a|>", "<|a|>x", "  ", "   "));

		assertThat(pieces.cut("<|a|>xy<|a|>   z    ")).containsExactly("<|a|>x", "y", "<|a|>", "   ", "z", "   ", " ");
		assertThat(pieces.cut("<|b|> none")).containsExactly("<|b|> none");
		assertThat(new SpecialPieces(List.of()).cut("<|a|>")).containsExactly("<|a|>");
	}

	@Test
	@DisplayName("the same runs as searching the rest of the text for every piece")
	void sameAsSearchingEveryPiece() {
		Random random = new Random(3);
		for (int round = 0; round < 2000; round++) {
			List<String> pieces = new ArrayList<>();
			for (int i = random.nextInt(6); i >= 0; i--)
				pieces.add(text(random, 1 + random.nextInt(4)));
			String text = text(random, 1 + random.nextInt(40));
			assertThat(new SpecialPieces(pieces).cut(text)).as("%s in \"%s\"", pieces, text)
					.isEqualTo(searchEveryPiece(pieces, text));
		}
	}

	private static String text(Random random, int length) {
		return random.ints(length, 0, 4).collect(StringBuilder::new, (s, i) -> s.append("<|a ".charAt(i)), StringBuilder::append)
				.toString();
	}

	/** The replaced loop: quadratic when pieces are many and frequent. */
	private static List<String> searchEveryPiece(List<String> pieces, String text) {
		List<String> longestFirst = pieces.stream().sorted(Comparator.comparingInt(String::length).reversed()).toList();
		List<String> out = new ArrayList<>();
		int pos = 0;
		outer: while (pos < text.length()) {
			for (String piece : longestFirst)
				if (text.startsWith(piece, pos)) {
					out.add(piece);
					pos += piece.length();
					continue outer;
				}
			int next = text.length();
			for (String piece : longestFirst) {
				int at = text.indexOf(piece, pos);
				if (at != -1 && at < next)
					next = at;
			}
			out.add(text.substring(pos, next));
			pos = next;
		}
		return out;
	}
}
