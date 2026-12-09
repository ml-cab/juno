/*
 * Created by Yevhen Soldatov
 * Initial implementation: 2026
 *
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
import java.util.Collections;
import java.util.Set;
import java.util.TreeSet;
import java.util.logging.Logger;

import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.node.RocmAvailability;


/**
 * Factory that selects the correct ForwardPassHandler implementation by reading
 * {@code general.architecture} from GGUF metadata.
 *
 * <p>
 * Architecture dispatch table:
 * <ul>
 * <li>{@code phi2} → {@link Phi2TransformerHandler}
 * <li>{@code phi3} → {@link Phi3TransformerHandler}
 * <li>{@code qwen3} → {@link Qwen3TransformerHandler}
 * <li>{@code qwen3moe} → {@link Qwen3MoeTransformerHandler}
 * <li>{@code llama}, {@code mistral}, {@code tinyllama}, {@code qwen2},
 *     {@code qwen2.5} → {@link LlamaTransformerHandler}
 * <li>everything else → rejected with an {@link IOException} naming the
 *     architecture (see {@link LlamaFamilyArchitectures})
 * </ul>
 *
 * <p>
 * Adding support for a new architecture requires only:
 * <ol>
 * <li>Implement a new {@link ForwardPassHandler} subclass.
 * <li>Add a {@code case} branch here.
 * </ol>
 *
 * <p>
 * Usage:
 * 
 * <pre>{@code
 * ForwardPassHandler handler = ForwardPassHandlerLoader.load(modelPath, shardContext);
 * }</pre>
 */
public final class ForwardPassHandlerLoader {

	private static final Logger log = Logger.getLogger(ForwardPassHandlerLoader.class.getName());

	/** Architectures with a dedicated handler; keep in sync with the switch in {@code load}. */
	private static final Set<String> DEDICATED_HANDLER_ARCHITECTURES = Set.of("phi2", "phi3", "qwen3", "qwen3moe");

	private ForwardPassHandlerLoader() {
	}

	/**
	 * Open the GGUF file, read {@code general.architecture}, and return the
	 * appropriate handler with weights fully loaded for the given shard.
	 *
	 * <p>The compute backend is selected automatically:
	 * <ul>
	 * <li>If {@code JUNO_USE_GPU=true} (system property) <em>and</em> a CUDA
	 *     device is present, a {@link CudaMatVec} backed by
	 *     {@link GpuContext#shared(int) GpuContext.shared(dev)} is used with
	 *     {@code dev = Integer.getInteger("juno.cuda.device", 0)}.
	 * <li>Otherwise {@link CpuMatVec#INSTANCE} is used.
	 * </ul>
	 *
	 * @param modelPath path to the GGUF file
	 * @param context   shard assignment (layers, embedding flags)
	 * @return a ready-to-use {@link ForwardPassHandler}
	 * @throws IOException if the file cannot be opened or a tensor is missing
	 */
	public static ForwardPassHandler load(Path modelPath, ShardContext context) throws IOException {
		return load(modelPath, context, selectBackend());
	}

	/**
	 * Selects the compute backend based on the {@code JUNO_USE_GPU} system property
	 * and runtime CUDA availability.
	 *
	 * <p>Returns {@link CudaMatVec} when {@code JUNO_USE_GPU=true} and at least one
	 * CUDA device is detected; falls back to {@link CpuMatVec#INSTANCE} otherwise.
	 */
	public static MatVec selectBackend() {
		boolean useGpu = "true".equalsIgnoreCase(System.getProperty("JUNO_USE_GPU", "false"));
		return pickMatVec(useGpu);
	}

	/**
	 * Backend selection for LoRA training / inference when the caller does not pass
	 * an explicit {@link MatVec}. Treats an unset {@code JUNO_USE_GPU} property as
	 * {@code true} so GPU is used whenever CUDA is available (override with
	 * {@code JUNO_USE_GPU=false} or {@code --cpu}).
	 *
	 * <p>Prefer {@link LoraTrainDevice#selectBackend(String)} when
	 * {@code --lora-train-device} is available.
	 */
	public static MatVec selectLoraBackend() {
		return LoraTrainDevice.selectBackend(LoraTrainDevice.AUTO);
	}

	/**
	 * Fail-closed GPU MatVec for {@code --lora-train-device=gpu}. Does not fall back
	 * to CPU when bindings are missing or the device index is out of range.
	 */
	public static MatVec requireGpuLoraBackend() {
		boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
		if (!gpuAvailable) {
			throw new IllegalStateException(
					"--lora-train-device=gpu requires a CUDA or ROCm device, but none is available. "
							+ "Use --lora-train-device=auto to fall back, or --lora-train-device=cpu.");
		}
		int dev = Math.max(0, Integer.getInteger("juno.gpu.device", Integer.getInteger("juno.cuda.device", 0)));
		int devCount = CudaAvailability.isAvailable() ? CudaAvailability.deviceCount()
				: RocmAvailability.deviceCount();
		if (dev >= devCount) {
			throw new IllegalStateException("--lora-train-device=gpu: juno.gpu.device=" + dev
					+ " is out of range (deviceCount=" + devCount + ").");
		}
		MatVec mv = GpuContext.shared(dev).createMatVec();
		if (!(mv instanceof GpuMatVec)) {
			throw new IllegalStateException(
					"--lora-train-device=gpu could not create a GPU MatVec (got "
							+ mv.getClass().getSimpleName() + ").");
		}
		return mv;
	}

	private static MatVec pickMatVec(boolean useGpu) {
		boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
		if (useGpu && gpuAvailable) {
			// juno.gpu.device is the canonical property; juno.cuda.device is the legacy fallback.
			int dev = Math.max(0, Integer.getInteger("juno.gpu.device",
					Integer.getInteger("juno.cuda.device", 0)));
			int devCount = CudaAvailability.isAvailable()
				? CudaAvailability.deviceCount() : RocmAvailability.deviceCount();
			if (dev >= devCount) {
				log.warning("juno.gpu.device=" + dev + " out of range — using CpuMatVec");
				return CpuMatVec.INSTANCE;
			}
			return GpuContext.shared(dev).createMatVec();
		}
		log.info("Using CpuMatVec backend (useGpu=" + useGpu + ", gpuAvailable=" + gpuAvailable + ")");
		return CpuMatVec.INSTANCE;
	}

	/** Package-visible for {@link LoraTrainDevice#selectBackend} auto path. */
	static MatVec selectLoraBackendAuto() {
		String p = System.getProperty("JUNO_USE_GPU");
		boolean useGpu = p == null || "true".equalsIgnoreCase(p);
		return pickMatVec(useGpu);
	}

	/**
	 * Open the GGUF file, read {@code general.architecture}, and return the
	 * appropriate handler wired with the specified {@link MatVec}.
	 *
	 * <p>Use this overload when the compute substrate differs from the default CPU
	 * backend — for example, to use {@link CudaMatVec} on GPU nodes:
	 *
	 * <pre>{@code
	 * GpuContext ctx = GpuContext.shared(0);
	 * ForwardPassHandler h = ForwardPassHandlerLoader.load(modelPath, shard, new CudaMatVec(ctx));
	 * }</pre>
	 *
	 * @param modelPath path to the GGUF file
	 * @param context   shard assignment (layers, embedding flags)
	 * @param backend   compute backend to inject into the handler
	 * @return a ready-to-use {@link ForwardPassHandler}
	 * @throws IOException if the file cannot be opened or a tensor is missing
	 */
	public static ForwardPassHandler load(Path modelPath, ShardContext context, MatVec backend)
			throws IOException {
		return load(modelPath, context, backend, null);
	}

	/**
	 * Load a handler with pre-trained LoRA adapters applied for inference.
	 *
	 * <p>When {@code adapters} is non-null the handler is selected by
	 * {@link LoraTrainingHandlerFactory} (architecture allowlist). The adapters
	 * are loaded read-only — no optimizer is attached.
	 *
	 * <p>When {@code adapters} is {@code null} this method behaves identically to
	 * {@link #load(Path, ShardContext, MatVec)}.
	 */
	/**
	 * Says once, at startup, that a dedicated handler outside the device-resident
	 * region keeps the host-driven path for one request and for a decode batch.
	 */
	static void announceNoDecodeRegion(java.util.logging.Logger log, String arch) {
		if (DEDICATED_HANDLER_ARCHITECTURES.contains(arch) && GpuResidencyOptions.unsupportedArchitectureReason(arch) != null)
			GpuResidencyOptions.announceUnsupported(log, "the " + arch + " handler",
					"has no device-resident decode region (the LLaMA-family, Phi-3 and Qwen3 handlers do), so its decode,"
							+ " one request or a batch (--parallel, continuous schedule), stays host-driven");
	}

	public static ForwardPassHandler load(Path modelPath, ShardContext context, MatVec backend,
			LoraAdapterSet adapters) throws IOException {
		String arch = readArchitecture(modelPath);
		if (EncoderArchitectures.isEncoder(arch))
			throw new UnsupportedModelException("'" + arch + "' is an embedding model (text encoder) in " + modelPath
					+ ": it generates no text. Serve it with ./juno local, which answers POST /v1/embeddings.");
		log.info("Detected architecture: " + arch + "  backend=" + backend.getClass().getSimpleName()
				+ "  file=" + modelPath + "  lora=" + (adapters != null ? adapters.size() + " adapters" : "none"));

		if (adapters != null) {
			log.info("LoRA adapters present — routing via LoraTrainingHandlerFactory");
			return LoraTrainingHandlerFactory.create(modelPath, context, adapters, backend);
		}

		announceNoDecodeRegion(log, arch);
		if (backend instanceof GpuMatVec)
			GpuAttentionSupport.announceCpuOnlyHandler(arch);

		return switch (arch) {
		case "phi2" -> {
			log.info("Routing to Phi2TransformerHandler (phi2 parallel-attn+FFN, LayerNorm, GELU)");
			yield Phi2TransformerHandler.load(modelPath, context, backend);
		}
		case "phi3" -> {
			log.info("Routing to Phi3TransformerHandler (phi3 fused-QKV architecture)");
			yield Phi3TransformerHandler.load(modelPath, context, backend);
		}
		case "qwen3" -> {
			log.info("Routing to Qwen3TransformerHandler (qwen3 dense architecture)");
			yield Qwen3TransformerHandler.load(modelPath, context, backend);
		}
		case "qwen3moe" -> {
			log.info("Routing to Qwen3MoeTransformerHandler (qwen3moe MoE architecture)");
			yield Qwen3MoeTransformerHandler.load(modelPath, context, backend);
		}
		default -> {
			LlamaFamilyArchitectures.requireVerified(arch, modelPath);
			log.info("Routing to LlamaTransformerHandler (LLaMA-family architecture: " + arch + ")");
			yield LlamaTransformerHandler.load(modelPath, context, backend);
		}
		};
	}

	/**
	 * Whether {@link #load} has a verified handler for this {@code general.architecture}
	 * value (already lower-cased and stripped). Any other value is rejected at load.
	 */
	public static boolean isSupportedArchitecture(String architecture) {
		return DEDICATED_HANDLER_ARCHITECTURES.contains(architecture) || LlamaFamilyArchitectures.isVerified(architecture);
	}

	/** Every {@code general.architecture} value {@link #load} has a verified handler for. */
	public static Set<String> supportedArchitectures() {
		Set<String> all = new TreeSet<>(DEDICATED_HANDLER_ARCHITECTURES);
		all.addAll(LlamaFamilyArchitectures.verified());
		return Collections.unmodifiableSet(all);
	}

	// ── Helpers ───────────────────────────────────────────────────────────────

	/**
	 * Opens the GGUF file just long enough to read the {@code general.architecture}
	 * metadata key, then closes it. The caller's full load opens the file again.
	 *
	 * @return architecture string, lower-cased; {@code "llama"} when absent
	 */
	static String readArchitecture(Path modelPath) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			String arch = r.metaString("general.architecture");
			return arch != null ? arch.toLowerCase().strip() : "llama";
		}
	}

	/**
	 * LoRA training/playback architecture gate — delegates to
	 * {@link LoraTrainingHandlerFactory#requireSupported(String)}.
	 */
	static void requireLoraCompatibleArchitecture(String arch) {
		LoraTrainingHandlerFactory.requireSupported(arch);
	}
}