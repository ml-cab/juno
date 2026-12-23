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

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.Set;

/**
 * The pieces of a vocabulary that are cut out of a text whole, before anything is merged. The leftmost piece is cut
 * first, and the longest of those that start at the same character.
 *
 * <p>
 * The text is read once. Only a character that some piece starts with is compared with the pieces, so the cost does not
 * grow with the number of pieces a text holds times the length of what follows them.
 */
final class SpecialPieces {

	private final Set<String> pieces;
	/** Every character a piece starts with, once. */
	private final String firstCharacters;
	/** The pieces that start with the character at the same index of {@link #firstCharacters}, longest first. */
	private final String[][] startingWith;

	SpecialPieces(Collection<String> pieces) {
		this.pieces = Set.copyOf(pieces);
		firstCharacters = this.pieces.stream().map(p -> p.substring(0, 1)).distinct().collect(
				StringBuilder::new, StringBuilder::append, StringBuilder::append).toString();
		startingWith = new String[firstCharacters.length()][];
		for (int i = 0; i < startingWith.length; i++) {
			char first = firstCharacters.charAt(i);
			startingWith[i] = this.pieces.stream().filter(p -> p.charAt(0) == first)
					.sorted(Comparator.comparingInt(String::length).reversed()).toArray(String[]::new);
		}
	}

	/** Whether a run that {@link #cut} returned is one of the pieces; what lies between them never is. */
	boolean contains(String run) {
		return pieces.contains(run);
	}

	/** {@code text} as alternating runs of pieces and of what lies between them; no run is empty. */
	List<String> cut(String text) {
		if (pieces.isEmpty())
			return List.of(text);
		List<String> runs = new ArrayList<>();
		int between = 0;
		for (int i = 0; i < text.length();) {
			String piece = pieceAt(text, i);
			if (piece == null) {
				i++;
				continue;
			}
			if (i > between)
				runs.add(text.substring(between, i));
			runs.add(piece);
			i += piece.length();
			between = i;
		}
		if (between < text.length())
			runs.add(text.substring(between));
		return runs;
	}

	private String pieceAt(String text, int position) {
		int first = firstCharacters.indexOf(text.charAt(position));
		if (first >= 0)
			for (String piece : startingWith[first])
				if (text.startsWith(piece, position))
					return piece;
		return null;
	}
}
