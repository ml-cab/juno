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
package cab.ml.juno.master;

import java.io.IOException;
import java.io.PrintStream;
import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import cab.ml.juno.coordinator.EncoderApiServer;
import cab.ml.juno.master.ModelLiveChecks.LiveCheck;
import cab.ml.juno.node.EncoderConfig;
import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * The live checks of {@code ./juno test} for a dedicated embedding model, in place of the twelve text-generation
 * checks: the file loads as an encoder, a text embeds to a unit-length vector of the model's width, related texts
 * score above unrelated ones, an over-context text is refused, text generation is refused naming the model, and
 * the REST server answers {@code /v1/embeddings} and refuses chat. Local mode, CPU.
 */
final class EncoderLiveChecks {

	static final String QUESTION = "What is the capital of France?";
	static final String ANSWER = "Paris is the capital and most populous city of France.";
	static final String UNRELATED = "The quick brown fox jumps over the lazy dog.";

	private EncoderLiveChecks() {
	}

	static List<LiveCheck> run(Path model, PrintStream out) throws IOException {
		List<LiveCheck> results = new ArrayList<>();
		try (JunoPlayer player = JunoPlayer.builder(model).build()) {
			EncoderConfig c = player.isEmbeddingModel()
					? cab.ml.juno.node.TextEncoders.load(model).config() : null;
			add(results, out, 1, "loads as an embedding model", () -> c != null
					? pass(c.architecture() + ", " + c.layers() + " layers, width " + c.width() + ", context "
							+ c.contextLength() + ", pooling " + c.pooling().name().toLowerCase(Locale.ROOT))
					: fail("not an embedding model"));
			add(results, out, 2, "a text embeds to a unit-length vector of the model's width", () -> {
				float[] v = player.embed(QUESTION);
				double n = norm(v);
				return v.length == c.width() && Math.abs(n - 1) < 1e-4 ? pass(v.length + " values, norm " + fmt(n))
						: fail(v.length + " values, norm " + fmt(n));
			});
			add(results, out, 3, "a related text scores above an unrelated one", () -> {
				float[] q = player.embed(QUESTION), a = player.embed(ANSWER), u = player.embed(UNRELATED);
				double related = dot(q, a), unrelated = dot(q, u);
				String d = "cosine " + fmt(related) + " related, " + fmt(unrelated) + " unrelated";
				return related > unrelated ? pass(d) : fail(d);
			});
			add(results, out, 4, "a text over the context is refused naming the limit", () -> {
				try {
					player.embed("word ".repeat(c.contextLength() + 8));
					return fail("embedded without an error");
				} catch (IllegalArgumentException e) {
					return e.getMessage().contains(String.valueOf(c.contextLength())) ? pass(e.getMessage())
							: fail(e.getMessage());
				}
			});
			add(results, out, 5, "text generation is refused naming the model", () -> {
				try {
					player.chat(List.of(ChatMessage.user("hi")));
					return fail("chat() answered");
				} catch (UnsupportedOperationException e) {
					return e.getMessage().contains(player.modelId()) ? pass(e.getMessage()) : fail(e.getMessage());
				}
			});
			add(results, out, 6, "REST: /v1/embeddings answers, chat completions is HTTP 400", () -> rest(player));
		}
		return results;
	}

	private static String[] rest(JunoPlayer player) throws Exception {
		int port;
		try (ServerSocket s = new ServerSocket(0)) {
			port = s.getLocalPort();
		}
		EncoderApiServer server = player.startEmbeddingApiServer(port);
		try {
			HttpClient http = HttpClient.newHttpClient();
			String base = "http://localhost:" + port + "/v1/";
			HttpResponse<String> e = http.send(HttpRequest.newBuilder(URI.create(base + "embeddings"))
					.POST(HttpRequest.BodyPublishers.ofString("{\"input\": [\"" + QUESTION + "\"]}")).build(),
					HttpResponse.BodyHandlers.ofString());
			HttpResponse<String> chat = http.send(HttpRequest.newBuilder(URI.create(base + "chat/completions"))
					.POST(HttpRequest.BodyPublishers.ofString("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"))
					.build(), HttpResponse.BodyHandlers.ofString());
			String d = "embeddings " + e.statusCode() + ", chat " + chat.statusCode();
			return e.statusCode() == 200 && e.body().contains("\"embedding\"") && chat.statusCode() == 400
					&& chat.body().contains("model_is_embedding_only") ? pass(d) : fail(d);
		} finally {
			server.stop();
		}
	}

	private interface Check {
		String[] run() throws Exception;
	}

	private static void add(List<LiveCheck> results, PrintStream out, int n, String name, Check check) {
		String[] r;
		try {
			r = check.run();
		} catch (Exception | AssertionError e) {
			r = fail(e.getClass().getSimpleName() + ": " + e.getMessage());
		}
		LiveCheck c = new LiveCheck(n, name, r[0] != null, r[1]);
		results.add(c);
		out.printf(Locale.ROOT, "%s  %d. %s: %s%n", c.passed() ? "PASS" : "FAIL", n, name, c.detail());
	}

	private static String[] pass(String detail) {
		return new String[] { "pass", detail };
	}

	private static String[] fail(String detail) {
		return new String[] { null, detail };
	}

	private static double norm(float[] v) {
		return Math.sqrt(dot(v, v));
	}

	private static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += (double) a[i] * b[i];
		return s;
	}

	private static String fmt(double d) {
		return String.format(Locale.ROOT, "%.4f", d);
	}
}
