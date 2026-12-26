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

/** The layers each node of a cluster may keep on the one device all its nodes share. */
@DisplayName("SharedDeviceLayers")
class SharedDeviceLayersTest {

	private static final long MIB = 1L << 20;
	private static final long RESERVE = SharedDeviceLayers.NODE_RESERVE_BYTES;
	/** Layers and output projection of a 3.8B model at 4 bits. */
	private static final long LAYER = 72 * MIB, OUTPUT = 84 * MIB;
	private static final int NODES = 3;

	private static long[] layers(int n) {
		long[] bytes = new long[n];
		Arrays.fill(bytes, LAYER);
		return bytes;
	}

	private static int fitting(long free, int copies) {
		return SharedDeviceLayers.fitting(free, layers(32), OUTPUT, NODES, copies);
	}

	@Test
	@DisplayName("three whole copies that overfill the device get the largest count at which all three fit")
	void tensorNodesThatDoNotFitGetACountThatDoes() {
		long free = 7400 * MIB;
		int n = fitting(free, NODES);
		assertThat(n).isBetween(1, 31);
		assertThat(NODES * (RESERVE + n * LAYER)).isLessThanOrEqualTo(free);
		assertThat(NODES * (RESERVE + (n + 1) * LAYER)).isGreaterThan(free);
	}

	@Test
	@DisplayName("nodes that split the same model between them keep all of it on that device")
	void pipelineNodesHoldOneCopyBetweenThem() {
		assertThat(fitting(7400 * MIB, 1)).isEqualTo(32);
	}

	@Test
	@DisplayName("an output projection that does not fit costs a layer: a count of every layer uploads it too")
	void theOutputProjectionIsPartOfTheWholeModel() {
		long layersOnly = NODES * RESERVE + NODES * 32 * LAYER;
		assertThat(fitting(layersOnly + NODES * OUTPUT, NODES)).isEqualTo(32);
		assertThat(fitting(layersOnly + NODES * OUTPUT - 1, NODES)).isEqualTo(31);
	}

	@Test
	@DisplayName("a device smaller than the nodes' own needs gets no layer")
	void aFullDeviceGetsNoLayer() {
		assertThat(fitting(NODES * RESERVE, NODES)).isZero();
		assertThat(fitting(100 * MIB, NODES)).isZero();
	}
}
