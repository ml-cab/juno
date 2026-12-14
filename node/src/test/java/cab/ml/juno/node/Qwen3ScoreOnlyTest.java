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
package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The score-only Qwen3 load of a decoder reranker, on a synthetic file: the final-norm hidden state after a prefill is
 * bit-identical to the chat load's (the token rows come from the file's bytes, the same values), batched prefill
 * returns activations instead of logits, and a request for logits fails naming the mode.
 */
@DisplayName("Qwen3TransformerHandler score-only load")
class Qwen3ScoreOnlyTest {

	private static final int H = 256, HEADS = 8, VOCAB = 256, LAYERS = 2;

	@Test
	void hiddenStateEqualsChatLoadWithoutLmHead(@TempDir Path tmp) throws IOException {
		Path gguf = Qwen3AttentionNormTest.buildSyntheticQwen3GgufWithKeyLength(tmp, H, HEADS, 4, 32, LAYERS);
		ShardContext ctx = new ShardContext("n1", 0, LAYERS, true, true, VOCAB, H, HEADS);
		Qwen3TransformerHandler chat = Qwen3TransformerHandler.load(gguf, ctx, CpuMatVec.INSTANCE);
		Qwen3TransformerHandler score = Qwen3TransformerHandler.loadScoreOnly(gguf, ctx);
		int[] ids = { 3, 17, 250, 9, 41, 7 };
		int[] prefix = java.util.Arrays.copyOf(ids, ids.length - 1);

		BatchForwardResult c = chat.forwardBatch(BatchForwardRequest.withTokens("c", prefix, 0), ctx);
		BatchForwardResult s = score.forwardBatch(BatchForwardRequest.withTokens("s", prefix, 0), ctx);
		assertThat(c.isFinalNode()).isTrue();
		assertThat(s.isFinalNode()).as("score-only prefill returns activations, no logits").isFalse();

		float[] hc = chat.lastRmsHiddenForEmbedding(ForwardRequest.withTokens("c", ids, ids.length - 1), ctx).orElseThrow();
		float[] hs = score.lastRmsHiddenForEmbedding(ForwardRequest.withTokens("s", ids, ids.length - 1), ctx).orElseThrow();
		assertThat(hs).containsExactly(hc);

		assertThatThrownBy(() -> score.forward(ForwardRequest.withTokens("t", new int[] { 5 }, 0), ctx))
				.isInstanceOf(IllegalStateException.class).hasMessageContaining("score-only");
	}
}
