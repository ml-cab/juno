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

import java.io.IOException;
import java.nio.file.Path;
import java.util.OptionalInt;
import java.util.stream.IntStream;

/**
 * How many layers each node of a cluster may keep on the device when all its nodes share one.
 *
 * <p>Such nodes load at the same moment. Each reads the same free memory, and {@code --gpu-layers auto} plans the device
 * as if it were that node's own. Together they overfill it, and which node then keeps a layer or its attention on the CPU
 * is a race that falls differently at every start. CPU and GPU round differently, so two starts of the same cluster can
 * pick different words where two are almost equally likely. With the count from here every node fits, and every start
 * places the same work in the same place.
 */
public final class SharedDeviceLayers {

	/**
	 * Device memory left to each node beside its weights: the driver's context, the prefill window, the attention KV
	 * mirror. Three nodes with a 3.8B model held under 170 MiB each on a GTX 1080; the rest is room for other programs.
	 */
	static final long NODE_RESERVE_BYTES = 512L << 20;

	private SharedDeviceLayers() {
	}

	/**
	 * The {@code --gpu-layers} count at which every node fits on device 0, from the memory free now; empty when the whole
	 * model fits, when a count is already set, or without a usable GPU, where the nodes' own rule is right.
	 *
	 * @param nodes  nodes that share the device
	 * @param copies copies of a layer they hold: 1 when they split the layers, {@code nodes} when each loads them all
	 */
	public static OptionalInt cap(Path model, int nodes, int copies) throws IOException {
		if (!GpuLayerOffload.fromEnv().isAuto() || !(CudaAvailability.isAvailable() || RocmAvailability.isAvailable()))
			return OptionalInt.empty();
		try (GgufReader r = GgufReader.open(model); GpuContext device = GpuContext.init(0)) {
			GpuMatVec gpu = (GpuMatVec) device.createMatVec();
			int layers = LlamaConfig.from(r).numLayers();
			WeightUploadPlan plan = WeightUploadPlan.of(r, 0, layers, true,
					ExpandedWeightsNotice.Packing.of(gpu) == ExpandedWeightsNotice.Packing.KERNELS,
					gpu.supportsHalfResident() ? Short.BYTES : Float.BYTES);
			int fitting = fitting(device.freeVramBytes(),
					IntStream.range(0, layers).mapToLong(plan::layerBytes).toArray(), plan.outputBytes(), nodes, copies);
			return fitting == layers ? OptionalInt.empty() : OptionalInt.of(fitting);
		}
	}

	/**
	 * The largest count at which {@code copies} of the first layers fit beside every node's reserve. The output
	 * projection goes up with the last layer ({@link GpuLayerOffload#residentOutputProjection}), so it counts there.
	 */
	static int fitting(long freeBytes, long[] layerBytes, long outputBytes, int nodes, int copies) {
		long left = freeBytes - nodes * NODE_RESERVE_BYTES;
		int n = 0;
		while (n < layerBytes.length) {
			left -= copies * (layerBytes[n] + (n == layerBytes.length - 1 ? outputBytes : 0));
			if (left < 0)
				break;
			n++;
		}
		return n;
	}
}
