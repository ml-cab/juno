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

import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Collectors;

/**
 * What a launch is told when weights take more device memory than their file: matrices no packed kernel multiplies
 * ({@link MmqLayout}) are expanded to FP16 at upload, or to FP32 where the backend has no FP16 kernels, for as long as the
 * model is loaded. The notice names the formats, the backend and the bytes per weight, and gives the reason. Weights
 * that do not grow (packed ones, F16 in FP16) are not mentioned.
 *
 * <p>Console front ends print {@link #consoleNotice} before the load (they turn library logging off unless verbose);
 * a handler that uploads weights logs {@link #announce}, once per process and model, for every other entry point.
 */
public final class ExpandedWeightsNotice {

	private static final Logger log = Logger.getLogger(ExpandedWeightsNotice.class.getName());

	private static final Set<String> ANNOUNCED = ConcurrentHashMap.newKeySet();

	/** Whether an upload keeps the formats with a packed kernel packed and, when not, why not. */
	enum Packing {
		KERNELS(null),
		OFF("--mmq off"),
		NO_BACKEND_KERNELS("this backend has no packed kernels"),
		NOT_LOADED("the packed kernels did not load"),
		LORA_MICROBATCH("an explicit --lora-microbatch above 1 keeps no weights packed");

		private final String reason;

		Packing(String reason) {
			this.reason = reason;
		}

		/** Of a base-model upload to {@code gpu} under the current {@code --mmq}. */
		static Packing of(GpuMatVec gpu) {
			if (!isCuda(gpu.gpuContext().backendLabel()))
				return NO_BACKEND_KERNELS;
			if (!MmqOptions.fromEnv().preferMmq())
				return OFF;
			return gpu.supportsQ4KMmq() ? KERNELS : NOT_LOADED;
		}
	}

	private ExpandedWeightsNotice() {
	}

	/**
	 * The one-line notice a console front end prints for this launch, or {@code null} when no weights grow, the weights
	 * stay on the host, or {@code --mmq off} asked for FP16.
	 *
	 * @param r           the open model file
	 * @param lora        LoRA training or playback, which say their own ({@link LoraTrainNotices})
	 * @param cpu         the launch uses the CPU backend
	 * @param cudaBackend a GPU launch selects CUDA ({@link GpuAttentionSupport#cudaBackendExpected()})
	 */
	public static String consoleNotice(GgufReader r, boolean lora, boolean cpu, boolean cudaBackend) {
		String architecture = r.metaString("general.architecture");
		GpuLayerOffload layers = GpuLayerOffload.fromEnv();
		if (lora || cpu || !cudaBackend && !RocmAvailability.isAvailable() || architecture == null
				|| !ForwardPassHandlerLoader.isSupportedArchitecture(architecture)
				|| !GpuAttentionSupport.handlerRunsKernel(architecture)
				|| !layers.isAuto() && layers.resolvedCount(1) == 0
				|| cudaBackend && !MmqOptions.fromEnv().preferMmq())
			return null;
		Packing packing = cudaBackend ? Packing.KERNELS : Packing.NO_BACKEND_KERNELS;
		return text(wholeModel(r, true, packing, Short.BYTES), cudaBackend ? "cuda" : "rocm", packing, Short.BYTES);
	}

	/**
	 * Logs the notice, if there is one, once per process and model: a model split over several handlers of one process
	 * says it once. A WARNING, but an INFO line for {@code --mmq off}, which asked for it.
	 *
	 * @param output whether the handler uploads the output projection
	 */
	static void announce(String handler, GgufReader r, String backendLabel, Packing packing, int expandedBytes,
			boolean output) {
		String text = text(wholeModel(r, output, packing, expandedBytes), backendLabel, packing, expandedBytes);
		if (text != null && ANNOUNCED.add(r.metaString("general.name") + "\n" + text))
			log.log(packing == Packing.OFF ? Level.INFO : Level.WARNING, handler + ": " + text);
	}

	/**
	 * {@link #announce} for a LoRA handler's frozen weights, during playback only: training always expands them and says
	 * so itself ({@link LoraMmqPolicy#warnIfTrainIgnoresMmq}). The console prints it with the other LoRA notices.
	 */
	static void announceLoraPlayback(String handler, GgufReader r, GpuMatVec gpu, boolean output) {
		if (!LoraMmqPolicy.isPlaybackContext())
			return;
		Packing packing = Packing.of(gpu);
		if (packing == Packing.KERNELS && !LoraMmqPolicy.enabledForPlayback(gpu))
			packing = Packing.LORA_MICROBATCH;
		int bytes = LoraResidentWeights.expandedBytes(gpu);
		String text = text(wholeModel(r, output, packing, bytes), gpu.gpuContext().backendLabel(), packing, bytes);
		if (text != null && ANNOUNCED.add("lora\n" + r.metaString("general.name") + "\n" + text)) {
			log.warning(handler + ": " + text);
			LoraTrainNotices.add("LoRA playback: " + text);
		}
	}

	/** The notice for {@code plan}, or {@code null} when none of its weights grow. */
	static String text(WeightUploadPlan plan, String backendLabel, Packing packing, int expandedBytes) {
		// Reason to format to its bytes per weight in the file.
		Map<String, Map<String, Double>> grown = new TreeMap<>();
		for (WeightUploadPlan.Matrix m : plan.matrices())
			if (!m.packed() && m.deviceBytes() > m.fileBytes())
				grown.computeIfAbsent(reason(m, packing), k -> new TreeMap<>()).put(WeightDequantEvent.format(m.type()),
						(double) m.fileBytes() / ((long) m.rows() * m.cols()));
		if (grown.isEmpty())
			return null;
		return grown.entrySet().stream()
				.map(e -> String.format(Locale.ROOT, "%s (%s bytes per weight in the file), because %s",
						String.join(", ", e.getValue().keySet()),
						e.getValue().values().stream().map(b -> String.format(Locale.ROOT, "%.2f", b))
								.collect(Collectors.joining(", ")),
						e.getKey()))
				.collect(Collectors.joining("; ",
						String.format(Locale.ROOT, "weights expanded to %s on the %s device, %.1f bytes per weight: ",
								expandedBytes == Short.BYTES ? "FP16" : "FP32", isCuda(backendLabel) ? "CUDA" : "ROCm",
								(double) expandedBytes),
						""));
	}

	private static String reason(WeightUploadPlan.Matrix m, Packing packing) {
		if (packing.reason != null)
			return packing.reason;
		return DeviceQ4KMatrix.supportsType(m.type())
				? "a row of " + m.cols() + " weights does not fill whole blocks of " + MmqLayout.SUPER_BLOCK
				: "no packed kernel multiplies the format";
	}

	/** Every layer, not one shard's: which formats a file mixes can differ from layer to layer. */
	private static WeightUploadPlan wholeModel(GgufReader r, boolean output, Packing packing, int expandedBytes) {
		return WeightUploadPlan.of(r, 0, r.metaInt(r.metaString("general.architecture") + ".block_count", 0), output,
				packing == Packing.KERNELS, expandedBytes);
	}

	private static boolean isCuda(String backendLabel) {
		return "cuda".equals(backendLabel);
	}

	static void resetForTest() {
		ANNOUNCED.clear();
	}
}
