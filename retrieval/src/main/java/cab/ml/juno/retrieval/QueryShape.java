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

/**
 * Whether a query holds an identifier: a string whose exact form matters more than its meaning (a flag, a path, an
 * error code, a class name). This is the switch of the automatic mode: keyword search joins the vector search only for
 * such queries.
 */
public final class QueryShape {

	private QueryShape() {
	}

	/**
	 * {@code true} when a word of {@code query} starts with {@code --}, holds {@code _} or {@code /}, is camelCase,
	 * mixes letters and digits, or holds digits with an inner {@code -} or {@code .}. Hyphenated prose words, plain
	 * numbers and all-capital abbreviations do not count.
	 */
	public static boolean hasIdentifier(String query) {
		for (String raw : query.split("[\\s,;:!?()\"'`\\[\\]{}<>=]+")) {
			if (raw.startsWith("--") && raw.length() > 2)
				return true;
			String w = trim(raw);
			if (w.isEmpty())
				continue;
			boolean letter = false, digit = false, camel = false;
			for (int i = 0; i < w.length(); i++) {
				char c = w.charAt(i);
				letter |= Character.isLetter(c);
				digit |= Character.isDigit(c);
				if (i > 0 && Character.isUpperCase(c) && Character.isLowerCase(w.charAt(i - 1)))
					camel = true;
			}
			if (w.indexOf('_') >= 0 || w.indexOf('/') >= 0 || camel || letter && digit)
				return true;
			if (digit && (w.indexOf('-') > 0 || w.indexOf('.') > 0))
				return true;
		}
		return false;
	}

	private static String trim(String raw) {
		int s = 0, e = raw.length();
		while (s < e && !Character.isLetterOrDigit(raw.charAt(s)) && raw.charAt(s) != '/')
			s++;
		while (e > s && !Character.isLetterOrDigit(raw.charAt(e - 1)))
			e--;
		return raw.substring(s, e);
	}
}
