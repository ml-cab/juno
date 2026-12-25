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
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Splits a document into passages. Markdown with {@code ##} sections: one passage per section, its heading kept at the
 * front of the text, id {@code file#slug}, and the text before the first section as one passage under the file's
 * {@code #} title. Anything else: one passage per paragraph (blank-line separated), id
 * {@code file#n}. A passage longer than {@link #MAX_WORDS} words is split into parts {@code -2}, {@code -3}, ..., so
 * every passage fits an embedding model and a reranker.
 */
public final class Chunker {

	public static final int MAX_WORDS = 200;

	private Chunker() {
	}

	/** {@link #chunks(String, String, int)} with {@link #MAX_WORDS}. */
	public static List<Passage> chunks(String fileName, String content) {
		return chunks(fileName, content, MAX_WORDS);
	}

	/**
	 * The passages of a document, each at most {@code maxWords} words. Words are not tokens: text dense with identifiers
	 * or tables can take three tokens a word, so pick the limit for the embedding model's input length.
	 */
	public static List<Passage> chunks(String fileName, String content, int maxWords) {
		if (maxWords < 1)
			throw new IllegalArgumentException("maxWords must be >= 1, got " + maxWords);
		String text = content.replace("\r\n", "\n");
		List<Passage> out = new ArrayList<>();
		if (fileName.toLowerCase(Locale.ROOT).endsWith(".md") && text.contains("\n## ") || text.startsWith("## ")) {
			String[] sections = ("\n" + text).split("\n## ");
			addPreamble(out, fileName, sections[0], maxWords);
			java.util.Map<String, Integer> seen = new java.util.HashMap<>();
			for (int s = 1; s < sections.length; s++) {
				String section = sections[s];
				if (section.isBlank() || !section.contains("\n") && section.startsWith("# "))
					continue;
				int nl = section.indexOf('\n');
				String heading = (nl < 0 ? section : section.substring(0, nl)).strip();
				if (heading.startsWith("# ") || heading.isEmpty())
					continue;
				String body = nl < 0 ? "" : oneLine(section.substring(nl + 1));
				// a repeated heading gets _2, _3, ...: slugs hold only [a-z0-9-], so this cannot clash with a part's -2
				String slug = slug(heading);
				int count = seen.merge(slug, 1, Integer::sum);
				addParts(out, fileName, fileName + "#" + slug + (count == 1 ? "" : "_" + count), heading + ". " + body, maxWords);
			}
		} else {
			int n = 0;
			for (String para : text.split("\n\\s*\n"))
				if (!para.isBlank())
					addParts(out, fileName, fileName + "#" + (++n), oneLine(para), maxWords);
		}
		return out;
	}

	/**
	 * The text before the first {@code ##} section: its {@code #} title is the heading, label lines such as
	 * {@code (ch-1-1)=} are dropped, and a passage is made only when body text remains.
	 */
	private static void addPreamble(List<Passage> out, String fileName, String preamble, int maxWords) {
		String title = "";
		StringBuilder body = new StringBuilder();
		for (String line : preamble.split("\n")) {
			String l = line.strip();
			if (l.matches("\\(.*\\)=") || l.isEmpty() && body.isEmpty())
				continue;
			if (title.isEmpty() && body.isEmpty() && l.startsWith("# ")) {
				title = l.substring(2).strip();
				continue;
			}
			body.append(line).append('\n');
		}
		String b = oneLine(body.toString());
		if (b.isEmpty())
			return;
		String id = fileName + "#" + (title.isEmpty() ? "intro" : slug(title));
		addParts(out, fileName, id, title.isEmpty() ? b : title + ". " + b, maxWords);
	}

	private static void addParts(List<Passage> out, String source, String id, String text, int maxWords) {
		String[] words = text.strip().split("\\s+");
		if (words.length <= maxWords) {
			out.add(new Passage(id, source, text.strip()));
			return;
		}
		for (int i = 0, part = 1; i < words.length; i += maxWords, part++)
			out.add(new Passage(part == 1 ? id : id + "-" + part, source,
					String.join(" ", Arrays.copyOfRange(words, i, Math.min(words.length, i + maxWords)))));
	}

	private static String oneLine(String s) {
		return s.strip().replaceAll("\\s*\n\\s*", " ");
	}

	static String slug(String heading) {
		return heading.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "-").replaceAll("^-|-$", "");
	}
}
