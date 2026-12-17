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
package cab.ml.juno.player;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;


/**
 * The console of {@code ./juno local} on a reranker: a startup line saying what is served, the REST server when
 * {@code --api-port} is set, and a rerank loop (a line {@code query || document || document ...} in; the documents
 * by score out).
 */
final class RerankConsole {

	static final String SEPARATOR = "||";

	private RerankConsole() {
	}

	/** The startup line: model, architecture, context and where it runs. */
	static String startupLine(RerankModel m, int apiPort) {
		String line = String.format(Locale.ROOT, "Reranker %s (%s): context %d tokens per query/document pair, CPU. Reranking is on%s.",
				m.modelId(), m.architecture(), m.scorer().contextLength(),
				apiPort > 0 ? ": POST http://localhost:" + apiPort + "/v1/rerank" : " (console only; --api-port adds REST)");
		if (m.scorer() instanceof cab.ml.juno.node.RerankEncoder re && re.config().ropeFix() != null)
			line += String.format(Locale.ROOT,
					" The file's rotary metadata is a known defect of %s: corrected at load to base %s, linear factor %s"
							+ " (--ggufRopeFix false refuses the file).",
					re.config().ropeFix().model(), re.config().ropeFix().base(), re.config().ropeFix().factor());
		return line;
	}

	/**
	 * One answer of the rerank loop: {@code line} is {@code query || document || ...}.
	 *
	 * @throws IllegalArgumentException when the line has no document, or the model refuses the input
	 */
	static String describe(RerankModel m, String line) {
		String[] parts = line.split(java.util.regex.Pattern.quote(SEPARATOR), -1);
		if (parts.length < 2)
			throw new IllegalArgumentException("Type a query and at least one document: query " + SEPARATOR + " document "
					+ SEPARATOR + " document");
		List<String> docs = new ArrayList<>();
		for (int i = 1; i < parts.length; i++)
			docs.add(parts[i].strip());
		StringBuilder sb = new StringBuilder();
		int rank = 1;
		for (RerankModel.Ranked r : m.rerank(parts[0].strip(), docs))
			sb.append(String.format(Locale.ROOT, "%n  %d. [%d] %8.4f  %s", rank++, r.index(), r.score(),
					abbreviate(docs.get(r.index()))));
		return sb.toString();
	}

	private static String abbreviate(String s) {
		return s.length() <= 70 ? s : s.substring(0, 67) + "...";
	}

	/** The rerank loop on stdin until {@code exit}, {@code quit} or end of input. */
	static void loop(RerankModel m, PrintStream out) throws IOException {
		out.println();
		out.println(Color.DIM + "Type: query " + SEPARATOR + " document " + SEPARATOR
				+ " document ... and press Enter to rank the documents. Type 'exit' or Ctrl-C to quit." + Color.RESET);
		BufferedReader stdin = new BufferedReader(new InputStreamReader(System.in));
		while (true) {
			out.print(Color.CYAN_BOLD + "rerank> " + Color.RESET);
			out.flush();
			String line = stdin.readLine();
			if (line == null)
				break;
			line = line.strip();
			if (line.isEmpty())
				continue;
			if (line.equalsIgnoreCase("exit") || line.equalsIgnoreCase("quit"))
				break;
			try {
				out.println(Color.GREEN_BOLD + "ranked>" + Color.RESET + describe(m, line));
			} catch (IllegalArgumentException e) {
				out.println("ERROR: " + e.getMessage());
			}
		}
	}
}
