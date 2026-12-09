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
import java.util.Locale;

import cab.ml.juno.node.EncoderConfig;

/**
 * The console of {@code ./juno local} on an embedding model: a startup line saying what is served, the REST
 * server when {@code --api-port} is set, and an embed loop (a line of text in; its token count, dimensions and
 * the first values of its unit-length vector out).
 */
final class EncoderConsole {

	static final int SHOWN_VALUES = 8;

	private EncoderConsole() {
	}

	/** The startup line: model, architecture, pooling, size, context and where it runs. */
	static String startupLine(EncoderModel m, int apiPort) {
		EncoderConfig c = m.encoder().config();
		return String.format(Locale.ROOT,
				"Embedding model %s (%s): %d dimensions, context %d tokens, pooling %s, CPU. Embeddings are on%s.",
				m.modelId(), c.architecture(), c.width(), c.contextLength(), c.pooling().name().toLowerCase(Locale.ROOT),
				apiPort > 0 ? ": POST http://localhost:" + apiPort + "/v1/embeddings" : " (console only; --api-port adds REST)");
	}

	/** One answer of the embed loop. */
	static String describe(EncoderModel m, String text) {
		int tokens = m.tokenize(text).length;
		float[] v = m.embed(text);
		StringBuilder sb = new StringBuilder();
		sb.append(String.format(Locale.ROOT, "tokens %d  dimensions %d  [", tokens, v.length));
		for (int i = 0; i < Math.min(SHOWN_VALUES, v.length); i++)
			sb.append(i == 0 ? "" : ", ").append(String.format(Locale.ROOT, "%.4f", v[i]));
		return sb.append(v.length > SHOWN_VALUES ? ", ...]" : "]").toString();
	}

	/** The embed loop on stdin until {@code exit}, {@code quit} or end of input. */
	static void loop(EncoderModel m, PrintStream out) throws IOException {
		out.println();
		out.println(Color.DIM + "Type a text and press Enter to embed it. Type 'exit' or Ctrl-C to quit." + Color.RESET);
		BufferedReader stdin = new BufferedReader(new InputStreamReader(System.in));
		while (true) {
			out.print(Color.CYAN_BOLD + "text> " + Color.RESET);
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
				out.println(Color.GREEN_BOLD + "embed> " + Color.RESET + describe(m, line));
			} catch (IllegalArgumentException e) {
				out.println("ERROR: " + e.getMessage());
			}
		}
	}
}
