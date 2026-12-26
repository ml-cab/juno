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

import java.util.Arrays;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** The {@code --gpu-layers auto} stop rule every handler's weight upload asks, on a simulated device. */
@DisplayName("UploadStopRule")
class UploadStopRuleTest {

	private static final long SCRATCH = 100;
	/** Mirror bytes per layer on the device. */
	private static final long MIRROR = 10;

	private long free;

	private UploadStopRule rule(boolean auto) {
		return new UploadStopRule("test", auto, () -> free, SCRATCH, layers -> MIRROR * layers);
	}

	/** Uploads layers of {@code cost} bytes while the rule admits them, at most {@code layers}. */
	private int upload(UploadStopRule rule, int layers, long cost) {
		int n = 0;
		while (n < layers && rule.admitsLayer(n, cost)) {
			free -= cost;
			rule.layerUploaded();
			n++;
		}
		return n;
	}

	private static long[] layers(int n, long cost) {
		long[] l = new long[n];
		Arrays.fill(l, cost);
		return l;
	}

	@Test
	@DisplayName("auto stops while the scratch and the mirror of every layer uploaded so far are still free")
	void autoKeepsTheReserve() {
		free = 1000;
		int n = upload(rule(true), 32, 200);
		// A fifth layer would leave nothing; four need 100 + 4 * 10 kept.
		assertThat(n).isEqualTo(4);
		assertThat(free).isGreaterThanOrEqualTo(SCRATCH + MIRROR * n);
	}

	@Test
	@DisplayName("the first layer is judged too: a card with no room for it beside the reserve takes none")
	void theFirstLayerIsJudged() {
		free = 309;
		assertThat(upload(rule(true), 32, 200)).isZero();
		free = 310;
		assertThat(upload(rule(true), 32, 200)).isEqualTo(1);
	}

	@Test
	@DisplayName("the mirror reserve counts the layer about to be uploaded, not only those already there")
	void theNextLayersMirrorIsReserved() {
		// After one layer: 319 free. A second leaves 119, enough for one layer's mirror (110), not for two (120).
		free = 519;
		assertThat(upload(rule(true), 32, 200)).isEqualTo(1);
		free = 520;
		assertThat(upload(rule(true), 32, 200)).isEqualTo(2);
	}

	@Test
	@DisplayName("each layer is judged by its own size: a small one still fits after a dear one, a dear one is seen coming")
	void eachLayerIsJudgedByItsOwnSize() {
		UploadStopRule rule = rule(true);
		free = 1000;
		assertThat(rule.admitsLayer(0, 500)).isTrue();
		free -= 500;
		rule.layerUploaded();
		assertThat(rule.admitsLayer(1, 50)).isTrue();
		assertThat(rule.admitsLayer(1, 380)).isTrue();
		assertThat(rule.admitsLayer(1, 381)).isFalse();
	}

	@Test
	@DisplayName("an explicit --gpu-layers count is the user's choice and is never stopped")
	void explicitCountsAreNotStopped() {
		free = 1000;
		assertThat(upload(rule(false), 5, 200)).isEqualTo(5);
		assertThat(rule(false).admitsOutputProjection(1_000_000)).isTrue();
	}

	@Test
	@DisplayName("a failed free-memory query does not block the upload; the allocator's refusal still ends it")
	void anUnknownFreeMemoryStandsAside() {
		free = 0;
		UploadStopRule rule = rule(true);
		assertThat(rule.admitsLayer(0, 200)).isTrue();
		rule.layerUploaded();
		assertThat(rule.admitsLayer(1, 200)).isTrue();
		assertThat(rule.admitsOutputProjection(1_000_000)).isTrue();
		assertThat(rule(true).budget(layers(3, 200), 50, 3)).isEqualTo(650);
	}

	@Test
	@DisplayName("the output projection goes to the device only when the reserve stays free beside it")
	void theOutputProjectionKeepsTheReserve() {
		free = 1000;
		UploadStopRule rule = rule(true);
		assertThat(upload(rule, 2, 200)).isEqualTo(2);
		// 600 free, two layers uploaded: 120 must stay.
		assertThat(rule.admitsOutputProjection(480)).isTrue();
		assertThat(rule.admitsOutputProjection(481)).isFalse();
	}

	@Test
	@DisplayName("the budget stated before the upload is what the upload then takes: whole, without the output, in part")
	void theBudgetIsWhatTheUploadTakes() {
		free = 10_000;
		assertThat(rule(true).budget(layers(4, 200), 300, 4)).as("everything").isEqualTo(1100);
		assertThat(free).as("a budget uploads nothing").isEqualTo(10_000);
		// Four layers leave 200 beside a reserve of 140: no room for the output projection.
		free = 1000;
		assertThat(rule(true).budget(layers(4, 200), 300, 4)).as("the layers only").isEqualTo(800);
		free = 700;
		long budget = rule(true).budget(layers(4, 200), 300, 4);
		assertThat(budget).as("two layers").isEqualTo(400).isEqualTo(200L * upload(rule(true), 4, 200));
	}

	@Test
	@DisplayName("an explicit count is budgeted whole, whatever is free")
	void anExplicitCountIsBudgetedWhole() {
		free = 100;
		assertThat(rule(false).budget(layers(3, 200), 0, 8)).isEqualTo(600);
	}
}
