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
package cab.ml.juno.retrieval;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The words of a text for keyword search, language-neutral. A text is cut into runs of letters, digits and the
 * identifier characters {@code _ - . /}; each run loses its leading and trailing non-letter, non-digit characters. Every
 * letter/digit part of a run is a token (lowercase), a camelCase part also gives its pieces, and a run of several parts
 * is also kept whole: {@code ERR_4021} gives {@code err}, {@code 4021}, {@code err_4021}, so an exact identifier matches
 * as one rare token while its pieces still match prose.
 */
public final class Tokens {

	private Tokens() {
	}

	public static List<String> of(String text) {
		List<String> out = new ArrayList<>();
		for (String run : runs(text)) {
			List<String> parts = parts(run);
			for (String part : parts) {
				out.add(part.toLowerCase(Locale.ROOT));
				List<String> camel = camelPieces(part);
				if (camel.size() > 1)
					for (String piece : camel)
						out.add(piece.toLowerCase(Locale.ROOT));
			}
			if (parts.size() > 1)
				out.add(run.toLowerCase(Locale.ROOT));
		}
		return out;
	}

	/** The runs of {@code text}, trimmed to start and end on a letter or digit; empty runs are dropped. */
	static List<String> runs(String text) {
		List<String> out = new ArrayList<>();
		int i = 0, n = text.length();
		while (i < n) {
			while (i < n && !isRunChar(text.charAt(i)))
				i++;
			int start = i;
			while (i < n && isRunChar(text.charAt(i)))
				i++;
			int s = start, e = i;
			while (s < e && !Character.isLetterOrDigit(text.charAt(s)))
				s++;
			while (e > s && !Character.isLetterOrDigit(text.charAt(e - 1)))
				e--;
			if (e > s)
				out.add(text.substring(s, e));
		}
		return out;
	}

	static boolean isRunChar(char c) {
		return Character.isLetterOrDigit(c) || c == '_' || c == '-' || c == '.' || c == '/';
	}

	/** The letter/digit parts of a run, in order. */
	static List<String> parts(String run) {
		List<String> out = new ArrayList<>();
		int i = 0, n = run.length();
		while (i < n) {
			while (i < n && !Character.isLetterOrDigit(run.charAt(i)))
				i++;
			int start = i;
			while (i < n && Character.isLetterOrDigit(run.charAt(i)))
				i++;
			if (i > start)
				out.add(run.substring(start, i));
		}
		return out;
	}

	/** A part split before each upper-case letter that follows a lower-case one; one piece when there is none. */
	static List<String> camelPieces(String part) {
		List<String> out = new ArrayList<>();
		int start = 0;
		for (int i = 1; i < part.length(); i++)
			if (Character.isUpperCase(part.charAt(i)) && Character.isLowerCase(part.charAt(i - 1))) {
				out.add(part.substring(start, i));
				start = i;
			}
		out.add(part.substring(start));
		return out;
	}
}
