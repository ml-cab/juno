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

package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.kvcache.ServeScheduleOptions;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.sampler.GbnfGrammar;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Reasoning kept apart from the answer on every generation path: one request, a static micro-batch, and the
 * continuous schedule. A reply's reasoning goes to {@link TokenConsumer#onReasoning} and
 * {@link GenerationResult#reasoning()}, its answer to {@link TokenConsumer#onToken} and {@link GenerationResult#text()};
 * the tags go nowhere; a grammar constrains the answer only.
 */
@DisplayName("GenerationLoop: reasoning apart from the answer")
class GenerationLoopReasoningTest {

	static final int PAD = 0, BOS = 1, EOS = 2, OPEN = 10, CLOSE = 11, NL = 12, SPACE = 46, VOCAB = 64;

	/** {@code a}..{@code z} are ids 20..45. */
	static int letter(char c) {
		return 20 + (c - 'a');
	}

	/**
	 * A vocabulary with {@code <think>} and {@code </think>} as one piece each, decoding to nothing. A prompt that
	 * ends inside an open {@code <think>} (the DeepSeek-R1 template) encodes to {@code BOS a <think> \n}, any other
	 * to {@code BOS a}.
	 */
	static final class ThinkingTokenizer implements Tokenizer {
		@Override
		public int[] encode(String text) {
			return text.endsWith("<think>\n") ? new int[] { BOS, letter('a'), OPEN, NL } : new int[] { BOS, letter('a') };
		}

		@Override
		public String decode(int[] ids) {
			StringBuilder sb = new StringBuilder();
			for (int id : ids)
				sb.append(decodeToken(id));
			return sb.toString();
		}

		@Override
		public String decodeToken(int id) {
			if (id == NL)
				return "\n";
			if (id == SPACE)
				return " ";
			if (id >= 20 && id < 46)
				return Character.toString('a' + (id - 20));
			return "";
		}

		@Override
		public int[] reasoningTagIds() {
			return new int[] { OPEN, CLOSE };
		}

		@Override
		public int bosTokenId() {
			return BOS;
		}

		@Override
		public int eosTokenId() {
			return EOS;
		}

		@Override
		public int padTokenId() {
			return PAD;
		}

		@Override
		public int vocabSize() {
			return VOCAB;
		}

		@Override
		public String modelType() {
			return "thinking";
		}

		@Override
		public boolean isReady() {
			return true;
		}
	}

	/** Picks the n-th generated token from a script, counted from the prompt's length. */
	static final class ScriptedPipeline implements InferencePipeline {
		private final int promptLen;
		private final int[] script;

		ScriptedPipeline(int promptLen, int... script) {
			this.promptLen = promptLen;
			this.script = script;
		}

		@Override
		public float[] forward(String requestId, int[] tokens, int startPos) {
			int n = tokens.length - promptLen;
			float[] logits = new float[VOCAB];
			logits[n >= 0 && n < script.length ? script[n] : EOS] = 100f;
			return logits;
		}

		@Override
		public int vocabSize() {
			return VOCAB;
		}
	}

	/** Records reasoning as R and answer text as C, in arrival order. */
	static final class Recorder implements TokenConsumer {
		final List<String> seen = Collections.synchronizedList(new ArrayList<>());

		@Override
		public void onToken(String piece, int tokenId, int position) {
			seen.add("C:" + piece);
		}

		@Override
		public void onReasoning(String piece, int tokenId, int position) {
			seen.add("R:" + piece);
		}
	}

	private RequestScheduler scheduler;

	@AfterEach
	void stop() {
		if (scheduler != null)
			scheduler.shutdown();
	}

	private static GenerationLoop loop(InferencePipeline pipeline) {
		return new GenerationLoop(new ThinkingTokenizer(), Sampler.create(), pipeline,
				new KVCacheManager(new GpuKVCache(16L * 1024 * 1024), new CpuKVCache(64)));
	}

	private static InferenceRequest request(String modelId, SamplingParams params) {
		return InferenceRequest.of(modelId, List.of(ChatMessage.user("q")), params, RequestPriority.NORMAL);
	}

	private static SamplingParams greedy() {
		return SamplingParams.deterministic().withMaxTokens(12);
	}

	/** The DeepSeek-R1 template: the prompt ends inside <think>. Reply: "a b" </think> "\n" "c" EOS. */
	private static ScriptedPipeline openedReply() {
		return new ScriptedPipeline(4, letter('a'), SPACE, letter('b'), CLOSE, NL, letter('c'), EOS);
	}

	@Test
	@DisplayName("a reply that opens inside reasoning: reasoning, then the answer; tags never sent")
	void opensInsideReasoning() {
		Recorder r = new Recorder();
		GenerationResult result = loop(openedReply()).generate(request("deepseek-r1", greedy()), r);
		assertThat(r.seen).containsExactly("R:a", "R: ", "R:b", "C:\n", "C:c");
		assertThat(result.reasoning()).isEqualTo("a b");
		assertThat(result.text()).isEqualTo("\nc");
		assertThat(result.generatedTokens()).as("reasoning tokens count toward the reply").isEqualTo(6);
	}

	@Test
	@DisplayName("a reply that writes <think> itself (the earlier template) is split the same way")
	void writesTheTagItself() {
		Recorder r = new Recorder();
		GenerationResult result = loop(new ScriptedPipeline(2, OPEN, letter('x'), CLOSE, letter('y'), EOS))
				.generate(request("llama3", greedy()), r);
		assertThat(r.seen).containsExactly("R:x", "C:y");
		assertThat(result.reasoning()).isEqualTo("x");
		assertThat(result.text()).isEqualTo("y");
	}

	@Test
	@DisplayName("no closing tag before max_tokens: all of it is reasoning, the answer is empty")
	void runsOutInsideReasoning() {
		GenerationResult result = loop(new ScriptedPipeline(4, letter('a'), letter('b'), letter('c'), letter('d')))
				.generate(request("deepseek-r1", SamplingParams.deterministic().withMaxTokens(3)), new Recorder());
		assertThat(result.reasoning()).isEqualTo("abc");
		assertThat(result.text()).isEmpty();
		assertThat(result.stopReason()).isEqualTo(GenerationResult.StopReason.MAX_TOKENS);
	}

	@Test
	@DisplayName("a grammar constrains the answer only: the reasoning before </think> is free")
	void grammarStartsAfterTheReasoning() {
		SamplingParams params = greedy().withGrammar(GbnfGrammar.parse("root ::= \"c\""));
		GenerationResult result = loop(openedReply()).generate(request("deepseek-r1", params), new Recorder());
		assertThat(result.reasoning()).as("'a', ' ' and 'b' are outside the grammar, and sampled").isEqualTo("a b");
		assertThat(result.text()).as("the answer follows the grammar").isEqualTo("c");
	}

	@Test
	@DisplayName("a grammar on a prompt that does not open <think> (the earlier template): the reasoning is opened, then free")
	void grammarOpensTheReasoningTheEarlierTemplateLeavesClosed() {
		// the earlier R1 template ends at the assistant piece (BOS a); with a grammar the loop appends <think>, as the
		// current template does, so the grammar cannot mask the reasoning away
		SamplingParams params = greedy().withGrammar(GbnfGrammar.parse("root ::= \"c\""));
		Recorder r = new Recorder();
		GenerationResult result = loop(new ScriptedPipeline(3, letter('a'), CLOSE, letter('c'), EOS))
				.generate(request("llama3", params), r);
		assertThat(result.reasoning()).isEqualTo("a");
		assertThat(result.text()).isEqualTo("c");
		assertThat(result.promptTokens()).as("the opening tag is part of the prompt").isEqualTo(3);
	}

	@Test
	@DisplayName("without a grammar the earlier template's prompt is left as it is")
	void noGrammarLeavesThePromptAlone() {
		GenerationResult result = loop(new ScriptedPipeline(2, letter('y'), EOS)).generate(request("llama3", greedy()),
				new Recorder());
		assertThat(result.promptTokens()).isEqualTo(2);
		assertThat(result.text()).isEqualTo("y");
	}

	@Test
	@DisplayName("a static micro-batch splits each reply as a lone request does")
	void staticBatch() {
		List<GenerationResult> results = loop(openedReply()).generateBatch(List.of(
				new BatchEntry(request("deepseek-r1", greedy()), TokenConsumer.discard()),
				new BatchEntry(request("deepseek-r1", greedy()), TokenConsumer.discard())));
		for (GenerationResult result : results) {
			assertThat(result.reasoning()).isEqualTo("a b");
			assertThat(result.text()).isEqualTo("\nc");
		}
	}

	@Test
	@DisplayName("the continuous schedule splits the reply, streamed and in the result")
	void continuousSchedule() throws Exception {
		scheduler = new RequestScheduler(8, loop(openedReply()), BatchConfig.of(4, 20),
				ServeScheduleOptions.parse("continuous"));
		Recorder r = new Recorder();
		GenerationResult result = scheduler.submit(request("deepseek-r1", greedy()), r).get(10, TimeUnit.SECONDS);
		assertThat(r.seen).containsExactly("R:a", "R: ", "R:b", "C:\n", "C:c");
		assertThat(result.reasoning()).isEqualTo("a b");
		assertThat(result.text()).isEqualTo("\nc");
	}

	@Test
	@DisplayName("the scheduler's wrapper forwards reasoning as reasoning")
	void schedulerKeepsTheChannel() throws Exception {
		scheduler = new RequestScheduler(8, loop(openedReply()), BatchConfig.of(1, 1));
		Recorder r = new Recorder();
		scheduler.submit(request("deepseek-r1", greedy()), r).get(10, TimeUnit.SECONDS);
		assertThat(r.seen).containsExactly("R:a", "R: ", "R:b", "C:\n", "C:c");
	}
}
