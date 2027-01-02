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

import java.util.concurrent.Future;

/** A request's consumer that also counts as cancelled once the caller cancels the request's future. */
record CancellableConsumer(TokenConsumer consumer, Future<?> future) implements TokenConsumer {

	@Override
	public void onToken(String piece, int tokenId, int position) {
		consumer.onToken(piece, tokenId, position);
	}

	@Override
	public void onReasoning(String piece, int tokenId, int position) {
		consumer.onReasoning(piece, tokenId, position);
	}

	@Override
	public void onPrefillStart(int promptTokens) {
		consumer.onPrefillStart(promptTokens);
	}

	@Override
	public void onPrefillComplete() {
		consumer.onPrefillComplete();
	}

	@Override
	public boolean batchEligible() {
		return consumer.batchEligible();
	}

	@Override
	public boolean cancelled() {
		return future.isCancelled() || consumer.cancelled();
	}
}
