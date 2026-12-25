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
package cab.ml.juno.retrieval.eval;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * Writes a {@link Report} as one self-contained XHTML file: inline style, no script, no external resource, so it opens
 * anywhere and can be passed on as it is. It holds the summary per question set, every question with its rank per arm,
 * and the report's header notes; nothing about the machine it ran on.
 */
public final class HtmlReport {

	private HtmlReport() {
	}

	public static void write(Report report, Path file) {
		try {
			Files.writeString(file, render(report), StandardCharsets.UTF_8);
		} catch (IOException e) {
			throw new UncheckedIOException(e);
		}
	}

	static String render(Report r) {
		StringBuilder b = new StringBuilder();
		b.append("<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n");
		b.append("<title>").append(esc(r.title())).append("</title>\n<style>\n");
		b.append("body{font-family:system-ui,sans-serif;margin:2em;max-width:72em;color:#222}");
		b.append("table{border-collapse:collapse;margin:0.5em 0 1.5em}th,td{border:1px solid #ccc;padding:0.25em 0.6em;text-align:right}");
		b.append("th{background:#f3f3f3}td.q{text-align:left}td.best{font-weight:bold}td.miss{color:#a00}");
		b.append("\n</style>\n</head>\n<body>\n");
		b.append("<h1>").append(esc(r.title())).append("</h1>\n<p>Embedding model <code>").append(esc(r.modelId()))
				.append("</code>, ").append(r.corpusSize()).append(" passages, ranks counted to ").append(r.candidates())
				.append(", created ").append(esc(r.created().toString())).append(".</p>\n");
		if (!r.notes().isEmpty()) {
			b.append("<ul>\n");
			r.notes().forEach((k, v) -> b.append("<li>").append(esc(k)).append(": ").append(esc(v)).append("</li>\n"));
			b.append("</ul>\n");
		}
		List<String> arms = r.arms();
		for (String set : r.sets()) {
			List<Question> qs = r.questions(set);
			b.append("<h2>").append(esc(set)).append(" (").append(qs.size()).append(" questions)</h2>\n");
			b.append("<table>\n<tr><th>arm</th><th>top-1</th><th>top-5</th><th>MRR</th></tr>\n");
			double best = arms.stream().mapToDouble(a -> r.result(set, a).mrr()).max().orElse(0);
			for (String arm : arms) {
				Report.Result x = r.result(set, arm);
				b.append("<tr><td>").append(esc(arm)).append("</td><td>").append(x.top1()).append('/').append(qs.size())
						.append("</td><td>").append(x.top5()).append('/').append(qs.size()).append("</td><td")
						.append(x.mrr() == best ? " class=\"best\"" : "").append('>')
						.append(String.format(Locale.ROOT, "%.3f", x.mrr())).append("</td></tr>\n");
			}
			b.append("</table>\n<table>\n<tr><th>#</th><th>question</th>");
			for (String arm : arms)
				b.append("<th>").append(esc(arm)).append("</th>");
			b.append("</tr>\n");
			for (int i = 0; i < qs.size(); i++) {
				b.append("<tr><td>").append(i + 1).append("</td><td class=\"q\">").append(esc(qs.get(i).text())).append("</td>");
				for (String arm : arms) {
					int rank = r.result(set, arm).ranks()[i];
					b.append(rank == 0 ? "<td class=\"miss\">-</td>" : "<td>" + rank + "</td>");
				}
				b.append("</tr>\n");
			}
			b.append("</table>\n");
		}
		b.append("<p>Rank: position of the first passage that answers the question; - when none is in the first ")
				.append(r.candidates()).append(". MRR: mean of 1 / rank.</p>\n</body>\n</html>\n");
		return b.toString();
	}

	static String esc(String s) {
		StringBuilder b = new StringBuilder(s.length());
		for (char c : s.toCharArray())
			switch (c) {
			case '<' -> b.append("&lt;");
			case '>' -> b.append("&gt;");
			case '&' -> b.append("&amp;");
			case '"' -> b.append("&quot;");
			case '\'' -> b.append("&#39;");
			default -> b.append(c);
			}
		return b.toString();
	}
}
