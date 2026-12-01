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

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Where a prefill window starts in a request's image: the number of image
 * tokens at prompt positions before the window's first position.
 *
 * <p>A long prompt reaches {@link VisionAwareForwardPassHandler#forwardBatch}
 * as several windows ({@code --prefill-batch}), each carrying only its own
 * token ids. The patch for an image token is the one whose index equals the
 * count of image tokens before it in the whole prompt, so a window that starts
 * part way through the image must continue from where the previous window
 * stopped, not from patch 0.
 *
 * <p>The count is kept per request and per window end position. A window at
 * position 0 starts at patch 0; any other window must start where an earlier
 * window of the same request ended, otherwise {@link #imagesBefore} throws
 * rather than splice the wrong patches. Repeating a window (same start) gives
 * the same count, so a retried window is spliced identically.
 *
 * <p>Thread-safe. Entries live until {@link #clear} for the request.
 */
final class ImageTokenCursor {

	private final ConcurrentHashMap<String, Map<Integer, Integer>> countsAtEnd = new ConcurrentHashMap<>();

	/**
	 * Image tokens before {@code startPosition} in request {@code requestId}.
	 *
	 * @throws IllegalStateException when {@code startPosition > 0} and no earlier
	 *                               window of this request ended there
	 */
	int imagesBefore(String requestId, int startPosition) {
		if (startPosition == 0)
			return 0;
		Map<Integer, Integer> ends = countsAtEnd.get(requestId);
		Integer n = ends == null ? null : ends.get(startPosition);
		if (n == null)
			throw new IllegalStateException("prefill window of request " + requestId + " starts at position "
					+ startPosition + ", but no earlier window of that request ended there; the image patches"
					+ " for this window cannot be placed");
		return n;
	}

	/** Records that the window ending before {@code endPosition} left {@code imagesBefore} image tokens behind it. */
	void windowDone(String requestId, int endPosition, int imagesBefore) {
		countsAtEnd.computeIfAbsent(requestId, k -> new ConcurrentHashMap<>()).put(endPosition, imagesBefore);
	}

	/** Forgets every window of {@code requestId}. Safe for an unknown request. */
	void clear(String requestId) {
		countsAtEnd.remove(requestId);
	}
}
