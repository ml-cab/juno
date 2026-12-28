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

import java.util.function.IntToLongFunction;
import java.util.function.LongSupplier;
import java.util.logging.Logger;
import java.util.stream.IntStream;

/**
 * The {@code --gpu-layers auto} stop rule of a handler's weight upload: another layer, or the output projection, goes to
 * the device only while what the forward pass allocates later still fits beside it. That is the narrowest prefill window,
 * the dequant scratch when packed weights cannot be multiplied by the tiled kernel, and one request's KV mirror
 * ({@link DeviceScratchBudget}). All of it is allocated after the upload, so a card filled until the allocator refuses
 * loads and decodes, and then runs out of memory on the first real prompt.
 *
 * <p>Weights are judged by what they take on the device ({@link WeightUploadPlan}), known before they are uploaded: a
 * format without a packed kernel counts at its expanded size, from the first layer on. The free memory is read anew
 * for each layer, since other programs share the card.
 *
 * <p>An explicit layer count is the user's choice and is never stopped. One instance serves one upload.
 */
final class UploadStopRule {

	private static final Logger log = Logger.getLogger(UploadStopRule.class.getName());

	private final String handler;
	private final boolean auto;
	private final LongSupplier freeBytes;
	private final long scratchBytes;
	private final IntToLongFunction mirrorBytes;

	private int uploaded;

	/**
	 * @param freeBytes    device bytes free now, 0 when the query fails
	 * @param scratchBytes what must stay free whatever is uploaded
	 * @param mirrorBytes  the KV mirror's reserve by layers on the device
	 */
	UploadStopRule(String handler, boolean auto, LongSupplier freeBytes, long scratchBytes,
			IntToLongFunction mirrorBytes) {
		this.handler = handler;
		this.auto = auto;
		this.freeBytes = freeBytes;
		this.scratchBytes = scratchBytes;
		this.mirrorBytes = mirrorBytes;
	}

	/**
	 * The rule for a shard of {@code layers} layers.
	 *
	 * @param handler label for log lines, e.g. {@code "Phi-3"}
	 * @param window  the shard's prefill-window shape
	 * @param fused   whether Q/K/V, and gate and up, are one matrix each (Phi-3)
	 * @param packed  whether K-quant weights are uploaded packed
	 * @param mirror  how the KV mirror is stored, or null when attention stays on the CPU
	 */
	static UploadStopRule of(String handler, GpuMatVec gpu, GpuLayerOffload policy, PrefillWindowRegion.Shape window,
			boolean fused, boolean packed, int layers, DeviceKvFormats mirror) {
		int kvDim = window.kvDim();
		long dequant = packed && KQuantGemmKernel.tryLoad() == null
				? DeviceScratchBudget.dequantScratchBytes(window.hidden(),
						fused ? window.qDim() + 2 * kvDim : Math.max(window.qDim(), kvDim),
						fused ? 2 * window.inter() : window.inter())
				: 0L;
		long scratch = DeviceScratchBudget.reserveBytes(
				PrefillWindowFootprint.bytes(window, fused, DeviceScratchBudget.RESERVED_WINDOW_ROWS), dequant);
		return new UploadStopRule(handler, policy.isAuto(), gpu.gpuContext()::freeVramBytes, scratch,
				mirror == null ? n -> 0L
						: n -> DeviceScratchBudget.kvMirrorReserveBytes(n, layers - n, kvDim, mirror));
	}

	/**
	 * What the upload is going to take, worked out and logged before it starts from the memory free now: the layers this
	 * rule admits one after the other and, when those are the whole shard, the output projection. An explicit layer
	 * count is budgeted as asked.
	 *
	 * @param layers      device bytes of each layer the policy wants, in upload order
	 * @param output      device bytes of the output projection, 0 when the shard has none
	 * @param shardLayers layers of the shard, on the device or not
	 * @return the budget in bytes
	 */
	long budget(long[] layers, long output, int shardLayers) {
		long free = freeBytes.getAsLong(), left = free, bytes = 0;
		int n = 0;
		while (n < layers.length && fits(left, layers[n], n + 1)) {
			bytes += layers[n];
			left = left > 0 ? left - layers[n] : left;
			n++;
		}
		boolean withOutput = output > 0 && n == shardLayers && fits(left, output, n);
		if (withOutput)
			bytes += output;
		log.info(handler + ": weight upload budget " + mib(bytes) + " MiB for " + n + " of " + shardLayers + " layers"
				+ (withOutput ? " and the output projection" : "") + "; " + mib(free) + " MiB free, "
				+ (auto ? mib(reserveBytes(n)) + " MiB kept for the forward pass" : "an explicit --gpu-layers keeps no reserve"));
		return bytes;
	}

	/** {@link #budget(long[], long, int)} of a shard's plan under {@code policy}. */
	long budget(WeightUploadPlan plan, GpuLayerOffload policy, int startLayer, int shardLayers, int totalLayers) {
		long[] wanted = IntStream.range(0, shardLayers)
				.filter(li -> policy.isAuto() || policy.residentForGlobalLayer(startLayer + li, totalLayers))
				.mapToLong(plan::layerBytes).toArray();
		return budget(wanted, plan.outputBytes(), shardLayers);
	}

	/**
	 * Whether the next layer, {@code deviceBytes} on the device, may be uploaded, with its own KV mirror counted; says so
	 * when it may not.
	 */
	boolean admitsLayer(int globalLayer, long deviceBytes) {
		if (fits(freeBytes.getAsLong(), deviceBytes, uploaded + 1))
			return true;
		log.info(handler + ": stopping GPU upload at global layer " + globalLayer + " to keep "
				+ mib(reserveBytes(uploaded + 1)) + " MiB free for the forward pass — remainder on CPU");
		return false;
	}

	/** Counts the layer just admitted as on the device. */
	void layerUploaded() {
		uploaded++;
	}

	/** Whether an output projection of {@code deviceBytes} may be uploaded after the layers; says so when not. */
	boolean admitsOutputProjection(long deviceBytes) {
		if (fits(freeBytes.getAsLong(), deviceBytes, uploaded))
			return true;
		log.info(handler + ": output projection stays on the CPU to keep " + mib(reserveBytes(uploaded))
				+ " MiB free for the forward pass");
		return false;
	}

	private boolean fits(long free, long deviceBytes, int deviceLayers) {
		return !auto || DeviceScratchBudget.canUploadAnotherLayer(free, deviceBytes, reserveBytes(deviceLayers));
	}

	private static long mib(long bytes) {
		return bytes >> 20;
	}

	private long reserveBytes(int deviceLayers) {
		return scratchBytes + mirrorBytes.applyAsLong(deviceLayers);
	}
}
