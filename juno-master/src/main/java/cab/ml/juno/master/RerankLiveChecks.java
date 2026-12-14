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

import cab.ml.juno.coordinator.RerankApiServer;
import cab.ml.juno.master.ModelLiveChecks.LiveCheck;
import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.RerankModel;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * The live checks of {@code ./juno test} for a reranker, in place of the twelve text-generation checks: the file
 * loads as a reranker, the answer to a question ranks above an unrelated text, a pair over the context is refused,
 * text generation and embeddings are refused naming the model, and the REST server answers {@code /v1/rerank} and
 * refuses {@code /v1/embeddings}. Local mode, CPU.
 */
final class RerankLiveChecks {

	private RerankLiveChecks() {
	}

	static List<LiveCheck> run(Path model, PrintStream out) throws IOException {
		List<LiveCheck> results = new ArrayList<>();
		try (JunoPlayer player = JunoPlayer.builder(model).build()) {
			add(results, out, 1, "loads as a reranker",
					() -> player.isReranker() ? pass(player.modelId()) : fail("not a reranker"));
			add(results, out, 2, "the answer ranks above an unrelated text", () -> {
				List<RerankModel.Ranked> r = player.rerank(EncoderLiveChecks.QUESTION,
						List.of(EncoderLiveChecks.UNRELATED, EncoderLiveChecks.ANSWER));
				String d = "answer " + fmt(score(r, 1)) + ", unrelated " + fmt(score(r, 0));
				return r.get(0).index() == 1 ? pass(d) : fail(d);
			});
			add(results, out, 3, "a pair over the context is refused naming the limit", () -> {
				try {
					player.rerank(EncoderLiveChecks.QUESTION, List.of("word ".repeat(contextLength(model) + 64)));
					return fail("scored without an error");
				} catch (IllegalArgumentException e) {
					return e.getMessage().contains("tokens per query/document pair") ? pass(e.getMessage())
							: fail(e.getMessage());
				}
			});
			add(results, out, 4, "text generation and embeddings are refused naming the model", () -> {
				String chat = refusal(() -> player.chat(List.of(ChatMessage.user("hi"))));
				String embed = refusal(() -> player.embed("hi"));
				return chat != null && embed != null && chat.contains(player.modelId()) && embed.contains(player.modelId())
						? pass("chat and embed refused")
						: fail("chat " + chat + "; embed " + embed);
			});
			add(results, out, 5, "REST: /v1/rerank answers, /v1/embeddings is HTTP 400", () -> rest(player));
		}
		return results;
	}

	/** The file's {@code <architecture>.context_length}: a pair one word per token past it is over the limit. */
	private static int contextLength(Path model) throws IOException {
		try (cab.ml.juno.node.GgufReader r = cab.ml.juno.node.GgufReader.open(model)) {
			String arch = r.metaString("general.architecture");
			return (int) r.metaLong(arch + ".context_length", 512);
		}
	}

	private static float score(List<RerankModel.Ranked> r, int index) {
		return r.stream().filter(x -> x.index() == index).findFirst().orElseThrow().score();
	}

	private static String refusal(Runnable call) {
		try {
			call.run();
			return null;
		} catch (UnsupportedOperationException e) {
			return e.getMessage();
		}
	}

	private static String[] rest(JunoPlayer player) throws Exception {
		int port;
		try (ServerSocket s = new ServerSocket(0)) {
			port = s.getLocalPort();
		}
		RerankApiServer server = player.startRerankApiServer(port);
		try {
			HttpClient http = HttpClient.newHttpClient();
			String base = "http://localhost:" + port + "/v1/";
			HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create(base + "rerank"))
					.POST(HttpRequest.BodyPublishers.ofString("{\"query\": \"" + EncoderLiveChecks.QUESTION
							+ "\", \"documents\": [\"" + EncoderLiveChecks.UNRELATED + "\", \"" + EncoderLiveChecks.ANSWER
							+ "\"]}"))
					.build(), HttpResponse.BodyHandlers.ofString());
			HttpResponse<String> e = http.send(HttpRequest.newBuilder(URI.create(base + "embeddings"))
					.POST(HttpRequest.BodyPublishers.ofString("{\"input\": \"hi\"}")).build(),
					HttpResponse.BodyHandlers.ofString());
			String d = "rerank " + r.statusCode() + ", embeddings " + e.statusCode();
			return r.statusCode() == 200 && r.body().contains("\"relevance_score\"") && e.statusCode() == 400
					&& e.body().contains("model_is_rerank_only") ? pass(d) : fail(d);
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

	private static String fmt(double d) {
		return String.format(Locale.ROOT, "%.4f", d);
	}
}
