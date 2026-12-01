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
package cab.ml.juno.vision;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.Arrays;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.Test;

import cab.ml.juno.node.BatchForwardRequest;
import cab.ml.juno.node.BatchForwardResult;
import cab.ml.juno.node.ShardContext;

/**
 * A prompt prefilled in several windows ({@code --prefill-batch}) must splice
 * the same patch at every image position as one window over the whole prompt:
 * patch numbering continues across windows instead of restarting at patch 0 in
 * each one (which fed every window the image's first patches only).
 */
@DisplayName("VisionAwareForwardPassHandler: chunked prefill splices the same patches as one window")
class VisionAwareForwardPassHandlerChunkedPrefillTest {

	private static final int IMAGE = 32000;
	private static final int HIDDEN = 8;
	private static final int PATCHES = 40;
	private static final ShardContext FIRST = new ShardContext("n1", 0, 4, true, true, 100, HIDDEN, 2);

	/** Text prefix, the image, text suffix: the layout of a vision chat prompt. */
	private static int[] prompt() {
		int[] p = new int[5 + PATCHES + 6];
		for (int i = 0; i < p.length; i++)
			p[i] = i >= 5 && i < 5 + PATCHES ? IMAGE : 10 + i;
		return p;
	}

	private static float[][] patches() {
		float[][] p = new float[PATCHES][HIDDEN];
		for (int i = 0; i < PATCHES; i++)
			for (int d = 0; d < HIDDEN; d++)
				p[i][d] = -(i + 1) * 100f - d;
		return p;
	}

	/** Prefills {@code prompt} in windows of {@code chunk} and returns every row the inner handler received. */
	private static float[] prefill(int chunk) {
		Capturing inner = new Capturing();
		VisionAwareForwardPassHandler h = new VisionAwareForwardPassHandler(inner, IMAGE, HIDDEN, "<image>");
		h.registerVisionEmbeddings("r", patches());
		int[] p = prompt();
		for (int pos = 0; pos < p.length; pos += chunk) {
			int end = Math.min(pos + chunk, p.length);
			h.forwardBatch(BatchForwardRequest.withTokens("r", Arrays.copyOfRange(p, pos, end), pos), FIRST);
		}
		return inner.rows;
	}

	@ParameterizedTest(name = "windows of {0}")
	@ValueSource(ints = { 32, 7, 1 })
	void chunkedWindowsMatchOneWindow(int chunk) {
		float[] whole = prefill(prompt().length);
		assertThat(whole).hasSize(prompt().length * HIDDEN);
		// The last image position holds the last patch in the one-window reference.
		int lastImageRow = 5 + PATCHES - 1;
		assertThat(Arrays.copyOfRange(whole, lastImageRow * HIDDEN, (lastImageRow + 1) * HIDDEN))
				.containsExactly(patches()[PATCHES - 1]);

		assertThat(prefill(chunk)).containsExactly(whole);
	}

	@Test
	@DisplayName("a window that does not follow an earlier window of the request fails closed")
	void windowWithoutPredecessorIsRefused() {
		VisionAwareForwardPassHandler h = new VisionAwareForwardPassHandler(new Capturing(), IMAGE, HIDDEN,
				"<image>");
		h.registerVisionEmbeddings("r", patches());
		int[] p = prompt();
		assertThatThrownBy(() -> h.forwardBatch(
				BatchForwardRequest.withTokens("r", Arrays.copyOfRange(p, 10, 20), 10), FIRST))
				.isInstanceOf(IllegalStateException.class).hasMessageContaining("position 10");
	}

	/** Appends every window's activation rows; text tokens embed as {@code id * 1000 + d}. */
	private static final class Capturing extends StubForwardPassHandler {
		float[] rows = new float[0];

		@Override
		public BatchForwardResult forwardBatch(BatchForwardRequest request, ShardContext context) {
			float[] a = request.activations();
			float[] all = Arrays.copyOf(rows, rows.length + a.length);
			System.arraycopy(a, 0, all, rows.length, a.length);
			rows = all;
			return new BatchForwardResult(request.requestId(), null, new float[100], request.windowSize(), 0L);
		}

		@Override
		public float[] embedToken(int tokenId) {
			float[] e = new float[HIDDEN];
			for (int d = 0; d < HIDDEN; d++)
				e[d] = tokenId * 1000f + d;
			return e;
		}
	}
}
