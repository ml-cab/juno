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
import java.util.concurrent.ConcurrentHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KvRows;
import cab.ml.juno.kvcache.DenseKvTensor;
import cab.ml.juno.kvcache.KvSessionStamp;
import cab.ml.juno.kvcache.PagedKvArena;
import cab.ml.juno.kvcache.SessionKvLayout;
import cab.ml.juno.kvcache.SessionKvTensor;

/**
 * Phi-3 family transformer forward pass with optional CUDA matmul.
 *
 * <h3>Phi-3 vs LLaMA tensor layout differences</h3>
 * <ol>
 * <li><b>Fused QKV projection</b>: {@code blk.{i}.attn_qkv.weight} shape
 * {@code [H + 2·kvDim, H]}. LLaMA stores separate {@code attn_q/k/v} tensors.
 * This handler keeps the fused tensor in one {@link GgufReader.QuantizedTensor}
 * and uses row-range matVec to extract Q (rows 0..H−1), K (rows H..H+kvDim−1),
 * V (rows H+kvDim..end).
 * <li><b>Fused gate+up FFN</b>: {@code blk.{i}.ffn_up.weight} shape
 * {@code [2·intermediateSize, H]}. Gate occupies rows 0..I−1, up rows I..2I−1.
 * Again kept fused and sliced at call-time.
 * </ol>
 *
 * <h3>Memory layout — why QuantizedTensor and not float[]</h3> Previous
 * versions called {@code GgufReader.tensor()} for every projection weight,
 * which dequantised the entire matrix to float32 eagerly:
 * 
 * <pre>
 *   phi-3.5-mini-instruct.Q4_K_M:
 *     32 layers × 7 projection matrices × avg ~65 MB (float32) ≈ 14.5 GB
 *     --heap 12g  →  OOM  →  Linux SIGKILL  ("Killed", no Java stack trace)
 * </pre>
 * 
 * All seven projection matrices are now stored as
 * {@link GgufReader.QuantizedTensor} (raw Q4_K bytes).
 * {@link LlamaTransformerHandler#matVec(GgufReader.QuantizedTensor, float[], int, int, int)}
 * dequantises one 256-element block at a time during the inner-product loop,
 * keeping the live float footprint at ≈1 kB instead of ≈65 MB per tensor.
 *
 * <p>When constructed with {@link CudaMatVec}, fused QKV and fused gate+up weights
 * are uploaded either packed ({@code --mmq on/auto}) — one physical matrix
 * per fused tensor, GEMV then host-slice — or dequantised and split into FP16
 * {@link DeviceHalfMatrix} slices. Non-fused projections use the same Q4 / FP16
 * choice via {@link MatVec#sgemv}, matching {@link LlamaTransformerHandler} on GPU.
 * 
 * <pre>
 *   Quantised weight memory (Q4_K, 4.5 bits/weight):
 *     32 layers × 7 matrices × avg ~9 MB (Q4_K raw) ≈ 2 GB  ≪  12 GB
 * </pre>
 * 
 * Small tensors (norm weights, token embeddings, output projection) are still
 * loaded as {@code float[]} because they are either tiny or require random
 * row-access patterns that are inconvenient with quantised storage.
 *
 * <h3>Thread safety</h3> Each request uses an isolated KV-cache entry keyed by
 * {@code requestId}. Multiple threads may call {@link #forward} concurrently
 * for distinct requests.
 */
public final class Phi3TransformerHandler implements ForwardPassHandler {

	private static final Logger log = Logger.getLogger(Phi3TransformerHandler.class.getName());

	// ── Loaded weights ────────────────────────────────────────────────────────

	private final LlamaConfig cfg;
	private final Phi3RopeConfig ropeCfg;
	/** Per local layer: its attention window ({@link SlidingWindow}), 0 for none. */
	private final int[] layerWindows;
	private final int startLayer;
	private final int endLayer;
	private final boolean hasEmbeddings;
	private final boolean hasOutputProj;

	// Small tensors: dequantised to float[] (each is at most a few hundred MB)
	private final float[] tokenEmbd; // [vocabSize × hiddenDim] – first node only
	private final float[] outputNorm; // [hiddenDim] – last node only
	private final float[] outputProj; // [vocabSize × hiddenDim] – last node only

	private final float[][] attnNorm; // [L][hiddenDim]
	private final float[][] ffnNorm; // [L][hiddenDim]

	// Large tensors: kept in quantised form to avoid OOM.
	// Shapes (logical):
	// attnQkv[li] → [H + kvDim + kvDim, H] (fused Q, K, V projections)
	// wo[li] → [H, H] (attention output projection)
	// ffnGateUp[li]→ [2 × intermediateSize, H] (fused gate + up projections)
	// wDown[li] → [H, intermediateSize]
	private final GgufReader.QuantizedTensor[] attnQkv;
	private final GgufReader.QuantizedTensor[] wo;
	private final GgufReader.QuantizedTensor[] ffnGateUp;
	private final GgufReader.QuantizedTensor[] wDown;

	private final MatVec backend;
	private final DeviceMatVecFallback matVecFallback = new DeviceMatVecFallback("Phi-3");
	/**
	 * Populated when {@link #backend} is {@link CudaMatVec} and upload succeeds;
	 * weights are stored in FP16 on the device (~half the VRAM of FP32). Cleared
	 * after failed upload so forward uses CPU quantised matmul.
	 */
	private DeviceHalfMatrix[] attnQDev = null;
	private DeviceHalfMatrix[] attnKDev = null;
	private DeviceHalfMatrix[] attnVDev = null;
	private DeviceHalfMatrix[] woDev = null;
	private DeviceHalfMatrix[] ffnGateDev = null;
	private DeviceHalfMatrix[] ffnUpDev = null;
	private DeviceHalfMatrix[] wDownDev = null;
	private DeviceHalfMatrix outputProjDev = null;
	/** The output projection in its file format, when a packed kernel multiplies it; {@link #outputProjDev} otherwise. */
	private DeviceQ4KMatrix outputProjQ4Dev = null;

	/**
	 * Packed residency when {@code --mmq} prefers it. Fused QKV /
	 * gate_up stay one physical matrix; forward runs one GEMV then host-slices
	 * the output into Q/K/V or gate/up.
	 */
	private DeviceQ4KMatrix[] attnQkvQ4Dev = null;
	private DeviceQ4KMatrix[] woQ4Dev = null;
	private DeviceQ4KMatrix[] ffnGateUpQ4Dev = null;
	private DeviceQ4KMatrix[] wDownQ4Dev = null;

	private final int gpuLayersResolved;

	/**
	 * GPU-resident attention kernel and its per-request device KV mirrors
	 * ({@code --gpu-attention}); {@code null} on the CPU backend, with the flag off,
	 * or on a backend without the kernel. Cleared by {@link #releaseGpuResources()}.
	 */
	private GpuAttentionMirror gpuAttention;

	/**
	 * The prefill-window device region (norms, matmuls, SwiGLU and residual adds on the
	 * device, and RoPE and attention too when the GPU attention mirror is active), or null
	 * on the CPU backend, when turned off, or after {@link #releaseGpuResources}.
	 */
	private PrefillWindowRegion prefillRegion;

	/**
	 * The device-resident decode region ({@code --gpu-residency}): norm, the fused
	 * Q/K/V projection read through row views, the extended RoPE, the KV append,
	 * attention and, where the layer's weights are on the device, the rest of the
	 * layer, with the residual row kept on the device between layers. Null when not
	 * requested or not runnable here, and after {@link #releaseGpuResources}.
	 */
	private ResidentQkvPath residentQkv;
	/** The decode batch device region over {@link #residentQkv}, or null (host-driven batch). */
	private ResidentBatchDecode residentBatch;

	/** Guards {@link #warnPrefillRegionFellBackOnce} so the hot path logs once. */
	private final java.util.concurrent.atomic.AtomicBoolean prefillRegionFallbackWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	// Per-request KV cache — lazily allocated and grown on demand.
	// Starts at INITIAL_SEQ_CAPACITY slots, doubles until MAX_SEQ_LEN.
	// Avoids the 554 MB eager pre-allocation that caused node JVM OOM during
	// multi-test runs against phi-3.5-mini with --heap 4g.
	private final Map<String, SessionKvTensor[]> kvCacheK = new ConcurrentHashMap<>();
	private final Map<String, SessionKvTensor[]> kvCacheV = new ConcurrentHashMap<>();
	private final SessionKvLayout kvLayout;
	/** Passes running per request, so evict reuses a request's KV tensors only once none is. */
	private final InFlightRequests inFlight = new InFlightRequests();

	// ── KV cache adapter (optional — null = dev/stub mode, no eviction) ──────
	private volatile NodeKVCacheAdapter kvAdapter;

	// ── Factory ───────────────────────────────────────────────────────────────

	/**
	 * Load weights from a Phi-3 GGUF file for the given shard range.
	 *
	 * @param modelPath path to the GGUF file (e.g.
	 *                  phi-3.5-mini-instruct.Q4_K_M.gguf)
	 * @param context   describes which layers/embeddings this node is responsible
	 *                  for
	 */
	public static Phi3TransformerHandler load(Path modelPath, ShardContext context) throws IOException {
		return load(modelPath, context, CpuMatVec.INSTANCE);
	}

	/**
	 * Load a Phi-3 shard with an explicit compute backend.
	 *
	 * <p>{@link CpuMatVec} keeps quantised weights on the host and uses block-wise
	 * dequantisation inside {@link LlamaTransformerHandler#matVec}. {@link CudaMatVec}
	 * dequantises once per matrix, uploads row-split fused slices as FP16 via
	 * {@link CudaMatVec#uploadHalf}, and runs mixed FP16/FP32 {@code cublasSgemmEx}
	 * each forward step.
	 */
	public static Phi3TransformerHandler load(Path modelPath, ShardContext context, MatVec backend)
			throws IOException {
		log.info("Loading Phi-3 GGUF shard: layers " + context.startLayer() + "–" + context.endLayer() + "  embd="
				+ context.hasEmbeddings() + "  outProj=" + context.hasOutputProjection() + "  backend="
				+ backend.getClass().getSimpleName() + "  file=" + modelPath);

		try (GgufReader r = GgufReader.open(modelPath)) {
			LlamaConfig cfg = LlamaConfig.from(r);
			log.info("Model: " + cfg);
			return new Phi3TransformerHandler(r, cfg, context, backend);
		}
	}

	private Phi3TransformerHandler(GgufReader r, LlamaConfig cfg, ShardContext ctx, MatVec backend) throws IOException {
		this.cfg = cfg;
		this.ropeCfg = Phi3RopeConfig.from(r, cfg);
		this.backend = backend;
		this.startLayer = ctx.startLayer();
		this.endLayer = ctx.endLayer();
		this.hasEmbeddings = ctx.hasEmbeddings();
		this.hasOutputProj = ctx.hasOutputProjection();
		this.layerWindows = SlidingWindow.forShard(r, ctx, log);
		this.kvLayout = SessionKvLayout.fromEnv(cfg.kvDim());
		log.info(kvLayout.policySummary());

		int L = endLayer - startLayer;
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int I = cfg.intermediateSize();

		// ── Small tensors: dequantise eagerly (float[]) ───────────────────────
		// tokenEmbd: [vocabSize × H]. Required for embedding lookup (random row
		// access) — quantised storage would complicate the index calculation.
		// outputProj: [vocabSize × H]. Usually tied to tokenEmbd; either way it
		// is loaded once and the float[] kept for the output matVec.
		// Both fit in a few hundred MB for typical Phi-3 models.
		this.tokenEmbd = hasEmbeddings ? r.tensor("token_embd.weight") : null;
		this.outputNorm = hasOutputProj ? r.tensor("output_norm.weight") : null;
		this.outputProj = hasOutputProj ? loadOutputProjection(r) : null;

		attnNorm = new float[L][];
		ffnNorm = new float[L][];

		// ── Large tensors: keep as QuantizedTensor (raw Q4_K bytes) ──────────
		attnQkv = new GgufReader.QuantizedTensor[L];
		wo = new GgufReader.QuantizedTensor[L];
		ffnGateUp = new GgufReader.QuantizedTensor[L];
		wDown = new GgufReader.QuantizedTensor[L];

		for (int li = 0; li < L; li++) {
			int i = li + startLayer;
			log.fine("Loading Phi-3 layer " + i + " weights...");

			// Norm weights are F32 scalars (hiddenDim each) — tiny, keep as float[]
			attnNorm[li] = r.tensor("blk." + i + ".attn_norm.weight");
			ffnNorm[li] = r.tensor("blk." + i + ".ffn_norm.weight");

			// Projection tensors: load raw quantised bytes.
			// Logical shapes:
			// attn_qkv.weight : [H + kvDim + kvDim, H]
			// attn_output.weight : [H, H]
			// ffn_up.weight : [2*I, H] (gate rows 0..I-1, up rows I..2I-1)
			// ffn_down.weight : [H, I]
			attnQkv[li] = r.tensorRaw("blk." + i + ".attn_qkv.weight");
			wo[li] = r.tensorRaw("blk." + i + ".attn_output.weight");
			ffnGateUp[li] = r.tensorRaw("blk." + i + ".ffn_up.weight");
			wDown[li] = r.tensorRaw("blk." + i + ".ffn_down.weight");

			logLayerMemory(i, H, kvDim, I, attnQkv[li], wo[li], ffnGateUp[li], wDown[li]);
		}

		// Before the upload: its stop rule reserves the KV mirror at the size this chooses.
		this.gpuAttention = GpuAttentionMirror.open(backend, "Phi-3", L, kvDim, cfg.numHeads(), cfg.headDim(),
				cfg.gqaRatio());
		if (backend instanceof GpuMatVec cuda) {
			gpuLayersResolved = uploadGpuWeights(cuda, r, L, H, kvDim, I);
		} else {
			gpuLayersResolved = 0;
		}
		// CpuMatVec: device fields stay null (defaults above).
		this.prefillRegion = openPrefillRegion(backend, L);
		this.residentQkv = GpuResidencyOptions.fromEnv().requested() ? openResidentQkv(backend, L) : null;
		this.residentBatch = ResidentBatchDecode.open("Phi-3", this.residentQkv);

		log.info("Phi-3 shard loaded — " + L + " layers, " + (hasEmbeddings ? "with embeddings, " : "")
				+ (hasOutputProj ? "with output projection" : "no output projection"));
	}

	private int uploadGpuWeights(GpuMatVec cuda, GgufReader r, int L, int H, int kvDim, int I) throws IOException {
		GpuLayerOffload policy = GpuLayerOffload.fromEnv();
		int totalLayers = cfg.numLayers();
		boolean tryMmq = MmqOptions.fromEnv().preferMmq() && cuda.supportsQ4KMmq();
		if (tryMmq)
			log.info(MmqOptions.ENABLED_NOTICE + " (mmq=" + MmqOptions.fromEnv().policyLabel() + ")");
		log.info("Uploading Phi-3 projection weights to GPU (FP16"
				+ (tryMmq ? ", packed when the type has a fused kernel" : "")
				+ ", gpu-layers=" + policy.policyLabel(totalLayers) + ")…");
		DeviceHalfMatrix[] qD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] kD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] vD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] woD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] gD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] uD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] dD = new DeviceHalfMatrix[L];
		DeviceQ4KMatrix[] qkvQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] woQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] gateUpQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] downQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceHalfMatrix outD = null;
		DeviceQ4KMatrix outQ4 = null;
		// The file's bytes, uploaded as they are when a packed kernel multiplies them; the CPU uses the float copy.
		GgufReader.QuantizedTensor outputQuant = hasOutputProj && tryMmq ? Q4KResidentUpload.outputProjection(r) : null;
		int resolvedGlobal = 0;
		try {
			UploadStopRule stop = UploadStopRule.of("Phi-3", cuda, policy, prefillRegionShape(), true, tryMmq, L,
					gpuAttention != null ? gpuAttention.formats() : null);
			if (policy.mode() != GpuLayerOffload.Mode.NONE)
				ExpandedWeightsNotice.announce("Phi-3", r, cuda.gpuContext().backendLabel(),
						ExpandedWeightsNotice.Packing.of(cuda), Short.BYTES, true);
			WeightUploadPlan plan = WeightUploadPlan.of(r, startLayer, endLayer, hasOutputProj, tryMmq, Short.BYTES);
			stop.budget(plan, policy, startLayer, L, totalLayers);
			for (int li = 0; li < L; li++) {
				int global = startLayer + li;
				if (!policy.isAuto() && !policy.residentForGlobalLayer(global, totalLayers))
					continue;
				if (!stop.admitsLayer(global, plan.layerBytes(li)))
					break;
				try {
					uploadPhi3Layer(cuda, li, H, kvDim, I, tryMmq,
							qD, kD, vD, woD, gD, uD, dD,
							qkvQ4, woQ4, gateUpQ4, downQ4);
					resolvedGlobal = Math.max(resolvedGlobal, global + 1);
					stop.layerUploaded();
				} catch (IllegalStateException ex) {
					if (!phi3HandleLayerOom(policy, ex, global))
						throw ex;
					break;
				}
			}
			boolean allLayersGpu = policy.isAuto()
					? resolvedGlobal >= totalLayers
					: policy.residentOutputProjection(totalLayers);
			if (hasOutputProj && allLayersGpu && stop.admitsOutputProjection(plan.outputBytes())) {
				try {
					int actualVocab = outputProj.length / H;
					if (Q4KResidentUpload.preferPacked(tryMmq, outputQuant, H))
						outQ4 = cuda.uploadKQuant(outputQuant.bytes(), actualVocab, H, outputQuant.type());
					else
						outD = cuda.uploadHalf(outputProj, actualVocab, H);
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					log.warning("Phi-3: OOM uploading output projection — using CPU matmul");
				}
			}
			this.attnQDev = qD;
			this.attnKDev = kD;
			this.attnVDev = vD;
			this.woDev = woD;
			this.ffnGateDev = gD;
			this.ffnUpDev = uD;
			this.wDownDev = dD;
			this.attnQkvQ4Dev = qkvQ4;
			this.woQ4Dev = woQ4;
			this.ffnGateUpQ4Dev = gateUpQ4;
			this.wDownQ4Dev = downQ4;
			this.outputProjDev = outD;
			this.outputProjQ4Dev = outQ4;
			if (policy.isAuto())
				policy = policy.withAutoResolved(resolvedGlobal);
			log.info("Phi-3 GPU weight upload complete (resolved gpu-layers="
					+ policy.resolvedCount(totalLayers)
					+ (tryMmq ? "+Q4K" : "") + ").");
			return policy.resolvedCount(totalLayers);
		} catch (IllegalStateException ex) {
			closeDeviceHalfMatrixArray(qD);
			closeDeviceHalfMatrixArray(kD);
			closeDeviceHalfMatrixArray(vD);
			closeDeviceHalfMatrixArray(woD);
			closeDeviceHalfMatrixArray(gD);
			closeDeviceHalfMatrixArray(uD);
			closeDeviceHalfMatrixArray(dD);
			Q4KResidentUpload.closeArray(qkvQ4);
			Q4KResidentUpload.closeArray(woQ4);
			Q4KResidentUpload.closeArray(gateUpQ4);
			Q4KResidentUpload.closeArray(downQ4);
			if (outD != null)
				outD.close();
			Q4KResidentUpload.closeQuietly(outQ4);
			if (policy.mode() == GpuLayerOffload.Mode.ALL && GpuLayerOffload.isVramOom(ex)) {
				log.warning("Phi-3: not enough GPU VRAM for resident weights (" + ex.getMessage()
						+ "). Using CPU quantised matmul.");
				this.attnQDev = this.attnKDev = this.attnVDev = null;
				this.woDev = this.ffnGateDev = this.ffnUpDev = this.wDownDev = null;
				this.attnQkvQ4Dev = this.woQ4Dev = this.ffnGateUpQ4Dev = this.wDownQ4Dev = null;
				this.outputProjDev = null;
				return 0;
			}
			throw ex;
		}
	}

	private void uploadPhi3Layer(GpuMatVec cuda, int li, int H, int kvDim, int I, boolean tryMmq,
			DeviceHalfMatrix[] qD, DeviceHalfMatrix[] kD, DeviceHalfMatrix[] vD, DeviceHalfMatrix[] woD,
			DeviceHalfMatrix[] gD, DeviceHalfMatrix[] uD, DeviceHalfMatrix[] dD,
			DeviceQ4KMatrix[] qkvQ4, DeviceQ4KMatrix[] woQ4, DeviceQ4KMatrix[] gateUpQ4,
			DeviceQ4KMatrix[] downQ4) {
		if (Q4KResidentUpload.preferPacked(tryMmq, attnQkv[li], H)) {
			qkvQ4[li] = cuda.uploadKQuant(attnQkv[li].bytes(), H + 2 * kvDim, H, attnQkv[li].type());
		} else {
			float[] qkvF = LlamaTransformerHandler.dequantize(attnQkv[li], H + 2 * kvDim, H);
			qD[li] = cuda.uploadHalf(rowMajorSlice(qkvF, 0, H, H), H, H);
			kD[li] = cuda.uploadHalf(rowMajorSlice(qkvF, H, kvDim, H), kvDim, H);
			vD[li] = cuda.uploadHalf(rowMajorSlice(qkvF, H + kvDim, kvDim, H), kvDim, H);
		}
		Q4KResidentUpload.uploadInto(cuda, wo[li], H, H, tryMmq, li, woD, woQ4);
		if (Q4KResidentUpload.preferPacked(tryMmq, ffnGateUp[li], H)) {
			gateUpQ4[li] = cuda.uploadKQuant(ffnGateUp[li].bytes(), 2 * I, H, ffnGateUp[li].type());
		} else {
			float[] gateUpF = LlamaTransformerHandler.dequantize(ffnGateUp[li], 2 * I, H);
			gD[li] = cuda.uploadHalf(rowMajorSlice(gateUpF, 0, I, H), I, H);
			uD[li] = cuda.uploadHalf(rowMajorSlice(gateUpF, I, I, H), I, H);
		}
		Q4KResidentUpload.uploadInto(cuda, wDown[li], H, I, tryMmq, li, dD, downQ4);
	}

	private boolean phi3HandleLayerOom(GpuLayerOffload policy, IllegalStateException ex, int globalLayer) {
		if (!GpuLayerOffload.isVramOom(ex))
			return false;
		if (policy.mode() == GpuLayerOffload.Mode.ALL)
			return false;
		log.warning("Phi-3: OOM at global layer " + globalLayer + " — partial GPU offload");
		return true;
	}

	private static void closeDeviceHalfMatrixArray(DeviceHalfMatrix[] a) {
		if (a == null)
			return;
		for (DeviceHalfMatrix m : a) {
			if (m != null && !m.isClosed())
				m.close();
		}
	}

	/**
	 * Builds the prefill-window device region over every layer whose projections are on
	 * the device: the fused Q/K/V and gate/up projections where they are packed, their
	 * FP16 row slices otherwise. The extended RoPE runs on the device, and attention moves
	 * into the region whenever the GPU attention mirror is active.
	 */
	private PrefillWindowRegion openPrefillRegion(MatVec backend, int L) {
		if (!(backend instanceof CudaMatVec))
			return null;
		PrefillWindowRegion.Layer[] layers = new PrefillWindowRegion.Layer[L];
		for (int li = 0; li < L; li++)
			layers[li] = PrefillWindowRegion.Layer.mixed(PrefillWindowRegion.Matrix.of(attnQkvQ4Dev, null, li),
					PrefillWindowRegion.Matrix.of(null, attnQDev, li), PrefillWindowRegion.Matrix.of(null, attnKDev, li),
					PrefillWindowRegion.Matrix.of(null, attnVDev, li), PrefillWindowRegion.Matrix.of(woQ4Dev, woDev, li),
					PrefillWindowRegion.Matrix.of(ffnGateUpQ4Dev, null, li),
					PrefillWindowRegion.Matrix.of(null, ffnGateDev, li), PrefillWindowRegion.Matrix.of(null, ffnUpDev, li),
					PrefillWindowRegion.Matrix.of(wDownQ4Dev, wDownDev, li), attnNorm[li], ffnNorm[li]);
		PrefillWindowRegion region = PrefillWindowRegion.create("Phi-3", backend, prefillRegionShape(), layers, ropeCfg,
				gpuAttention != null);
		return region == null ? null : region.withWindows(layerWindows);
	}

	private PrefillWindowRegion.Shape prefillRegionShape() {
		return new PrefillWindowRegion.Shape(cfg.hiddenDim(), cfg.hiddenDim(), cfg.kvDim(), cfg.intermediateSize(),
				cfg.numHeads(), cfg.numKvHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.rmsNormEps());
	}

	@Override
	public boolean prefillRegionActive() {
		return prefillRegion != null;
	}

	@Override
	public long prefillWindowDeviceBytes(int rows) {
		PrefillWindowRegion region = prefillRegion;
		return region == null ? 0L : region.windowDeviceBytes(rows);
	}

	@Override
	public long kvMirrorReserveDeviceBytes() {
		GpuAttentionMirror g = gpuAttention;
		return g == null ? 0L : g.reserveBytes(this::layerOnDevice);
	}

	@Override
	public void releaseGpuResources() {
		// The regions hold references to the device matrices below; close them first.
		if (residentBatch != null)
			residentBatch.close();
		residentBatch = null;
		if (residentQkv != null)
			residentQkv.close();
		residentQkv = null;
		if (prefillRegion != null)
			prefillRegion.close();
		prefillRegion = null;
		closeDeviceHalfMatrixArray(attnQDev);
		closeDeviceHalfMatrixArray(attnKDev);
		closeDeviceHalfMatrixArray(attnVDev);
		closeDeviceHalfMatrixArray(woDev);
		closeDeviceHalfMatrixArray(ffnGateDev);
		closeDeviceHalfMatrixArray(ffnUpDev);
		closeDeviceHalfMatrixArray(wDownDev);
		attnQDev = attnKDev = attnVDev = null;
		woDev = ffnGateDev = ffnUpDev = wDownDev = null;
		Q4KResidentUpload.closeArray(attnQkvQ4Dev);
		Q4KResidentUpload.closeArray(woQ4Dev);
		Q4KResidentUpload.closeArray(ffnGateUpQ4Dev);
		Q4KResidentUpload.closeArray(wDownQ4Dev);
		attnQkvQ4Dev = woQ4Dev = ffnGateUpQ4Dev = wDownQ4Dev = null;
		if (outputProjDev != null && !outputProjDev.isClosed())
			outputProjDev.close();
		outputProjDev = null;
		Q4KResidentUpload.closeQuietly(outputProjQ4Dev);
		outputProjQ4Dev = null;
		GpuAttentionMirror g = gpuAttention;
		gpuAttention = null;
		if (g != null)
			g.close();
	}

	@Override
	public boolean gpuAttentionActive() {
		return gpuAttention != null;
	}

	/** Whether the device-resident decode region ({@code --gpu-residency}) is active for this handler. */
	boolean gpuResidencyActive() {
		return residentQkv != null;
	}

	/** Whether a decode step of several requests runs in the device-resident batch region. */
	@Override
	public boolean batchDecodeRegionActive() {
		return residentBatch != null;
	}

	/** Whether the decode region runs whole layers: it attends on the device and at least one layer runs whole. */
	boolean gpuResidencyWholeLayerActive() {
		ResidentQkvPath path = residentQkv;
		if (path == null || gpuAttention == null || !path.attendsOnDevice())
			return false;
		for (int li = 0; li < endLayer - startLayer; li++)
			if (path.runsWholeLayer(li))
				return true;
		return false;
	}

	/**
	 * Builds the device-resident decode region when this model and backend can run
	 * it, and otherwise says once why not and returns null (today's path). The fused
	 * Q/K/V and gate/up tensors are read through row views; the rotation is the
	 * extended RoPE on the device ({@link CudaPhi3Rope}).
	 */
	private ResidentQkvPath openResidentQkv(MatVec backend, int L) {
		if (!(backend instanceof GpuMatVec cuda)) {
			GpuResidencyOptions.announceIfExplicit(log, "the CPU backend", "has no device to keep activations on");
			return null;
		}
		String reason = ResidentQkvPath.unsupportedReason(cuda.gpuContext(), cfg);
		if (reason != null) {
			GpuResidencyOptions.announceUnsupported(log, "architecture " + cfg.architecture(), reason);
			return null;
		}
		if (attnQkvQ4Dev == null) {
			GpuResidencyOptions.announceUnsupported(log, "this model's fused Q/K/V projections",
					"are not packed on the device (needs a file in a packed format and --mmq on or auto)");
			return null;
		}
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int I = cfg.intermediateSize();
		DeviceQ4KMatrix[] wq = new DeviceQ4KMatrix[L];
		DeviceQ4KMatrix[] wk = new DeviceQ4KMatrix[L];
		DeviceQ4KMatrix[] wv = new DeviceQ4KMatrix[L];
		DeviceQ4KMatrix[] gate = new DeviceQ4KMatrix[L];
		DeviceQ4KMatrix[] up = new DeviceQ4KMatrix[L];
		for (int li = 0; li < L; li++) {
			DeviceQ4KMatrix qkv = attnQkvQ4Dev[li];
			if (qkv != null && qkv.rows() == H + 2 * kvDim) {
				wq[li] = qkv.rowSlice(0, H);
				wk[li] = qkv.rowSlice(H, kvDim);
				wv[li] = qkv.rowSlice(H + kvDim, kvDim);
			}
			DeviceQ4KMatrix gateUp = ffnGateUpQ4Dev != null ? ffnGateUpQ4Dev[li] : null;
			if (gateUp != null && gateUp.rows() == 2 * I) {
				gate[li] = gateUp.rowSlice(0, I);
				up[li] = gateUp.rowSlice(I, I);
			}
		}
		CudaPhi3Rope rope = CudaPhi3Rope.tryCreate(cuda.gpuContext(), cfg.headDim(), ropeCfg);
		ResidentQkvPath path;
		try {
			path = ResidentQkvPath.create(cuda.gpuContext(), cfg, attnNorm, wq, wk, wv,
					new ResidentLayerTail.Weights(ffnNorm, woQ4Dev, gate, up, wDownQ4Dev), rope);
		} catch (RuntimeException e) {
			GpuResidencyOptions.announceUnsupported(log, "the device-resident decode region",
					"could not be built (" + e.getMessage() + ")");
			return null;
		}
		return ResidentQkvPath.activate(log, path.withWindows(layerWindows), L, gpuAttention != null);
	}

	/** Whether layer {@code li}'s Q/K/V projection runs on the device (a layer the KV mirror serves). */
	private boolean layerOnDevice(int li) {
		return (attnQkvQ4Dev != null && attnQkvQ4Dev[li] != null) || (attnQDev != null && attnQDev[li] != null);
	}

	/** The request's device KV mirrors, or {@code null} when the kernel path is not active. */
	private DeviceKvCache[] mirrorsFor(String requestId) {
		GpuAttentionMirror g = gpuAttention;
		return g != null ? g.layersFor(requestId) : null;
	}

	/** Contiguous row block {@code A[rowStart : rowStart+nRows, 0:cols]} in row-major {@code full}. */
	private static float[] rowMajorSlice(float[] full, int rowStart, int nRows, int cols) {
		float[] out = new float[nRows * cols];
		System.arraycopy(full, rowStart * cols, out, 0, nRows * cols);
		return out;
	}

	/**
	 * One fused Q4 GEMV then host-slice into {@code outA}/{@code outB} (and optional {@code outC});
	 * on the CPU from {@code quant} when the device runs out of memory.
	 */
	private void projectFusedQ4(GgufReader.QuantizedTensor quant, DeviceQ4KMatrix q4, float[] x, float[] outA,
			int aLen, float[] outB, int bLen, float[] outC, int cLen) {
		float[] full;
		try {
			full = backend.sgemv(q4, x);
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
			full = LlamaTransformerHandler.matVec(quant, x, 0, aLen + bLen + cLen, x.length);
		}
		System.arraycopy(full, 0, outA, 0, aLen);
		System.arraycopy(full, aLen, outB, 0, bLen);
		if (outC != null)
			System.arraycopy(full, aLen + bLen, outC, 0, cLen);
	}

	/** Fused-row projection into {@code out[0, rowEnd - rowStart)}; no allocation on the CPU path. */
	private float[] matVecFusedInto(GgufReader.QuantizedTensor quant, DeviceHalfMatrix half,
			float[] x, float[] out, int rowStart, int rowEnd, int cols) {
		if (half != null) {
			try {
				backend.sgemvInto(half, x, out);
				return out;
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		LlamaTransformerHandler.matVecEventInto(quant, x, out, rowStart, rowEnd, cols);
		return out;
	}

	/** Non-fused projection (wo / down: Q4, FP16 or CPU) into {@code out[0, rows)}; no allocation on the CPU path. */
	private float[] matVecProjInto(GgufReader.QuantizedTensor quant, DeviceQ4KMatrix q4, DeviceHalfMatrix half,
			float[] x, float[] out, int rows, int cols) {
		try {
			if (q4 != null) {
				backend.sgemvInto(q4, x, out);
				return out;
			}
			if (half != null) {
				backend.sgemvInto(half, x, out);
				return out;
			}
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
		}
		LlamaTransformerHandler.matVecEventInto(quant, x, out, 0, rows, cols);
		return out;
	}

	private final ThreadLocal<CpuDecodeScratch> decodeScratch = ThreadLocal.withInitial(this::newDecodeScratch);

	private CpuDecodeScratch newDecodeScratch() {
		return new CpuDecodeScratch(cfg);
	}

	private static void logLayerMemory(int layer, int H, int kvDim, int I, GgufReader.QuantizedTensor qkv,
			GgufReader.QuantizedTensor wo, GgufReader.QuantizedTensor gateUp, GgufReader.QuantizedTensor down) {
		long quantBytes = qkv.data().byteSize() + wo.data().byteSize() + gateUp.data().byteSize() + down.data().byteSize();
		long float32Bytes = (long) (H + 2L * kvDim) * H * 4 + (long) H * H * 4 + 2L * I * H * 4 + (long) H * I * 4;
		log.fine(String.format("Layer %d: quantised projection weights %.1f MB  (float32 equiv. would be %.1f MB)",
				layer, quantBytes / 1e6, float32Bytes / 1e6));
	}

	private static float[] loadOutputProjection(GgufReader r) throws IOException {
		if (r.hasTensor("output.weight")) {
			return r.tensor("output.weight");
		}
		log.info("output.weight not found — using tied embeddings as output projection");
		return r.tensor("token_embd.weight");
	}

	// ── ForwardPassHandler ────────────────────────────────────────────────────

	@Override
	public ForwardResult forward(ForwardRequest request, ShardContext context) {
		String id = request.requestId();
		inFlight.enter(id);
		try {
			return forwardUnguarded(request, context);
		} finally {
			inFlight.exit(id);
		}
	}

	private ForwardResult forwardUnguarded(ForwardRequest request, ShardContext context) {
		long start = System.nanoTime();

		ForwardPassEvent evt = new ForwardPassEvent();
		evt.begin();

		float[] x = getInitialActivation(request);
		x = runLayers(x, request.requestId(), request.startPosition());

		ForwardResult result;
		if (hasOutputProj) {
			float[] logits = outputProjection(x);
			result = ForwardResult.logits(request.requestId(), logits, System.nanoTime() - start);
		} else {
			result = ForwardResult.activations(request.requestId(), x, System.nanoTime() - start);
		}

		evt.handlerType = "phi3";
		evt.requestId = request.requestId();
		evt.startPosition = request.startPosition();
		evt.layerCount = endLayer - startLayer;
		evt.hasOutputProjection = hasOutputProj;
		evt.gpuLayers = gpuLayersResolved;
		evt.commit();

		return result;
	}

	@Override
	public Optional<float[]> lastRmsHiddenForEmbedding(ForwardRequest request, ShardContext context) {
		String id = request.requestId();
		inFlight.enter(id);
		try {
			return lastRmsHiddenForEmbeddingUnguarded(request, context);
		} finally {
			inFlight.exit(id);
		}
	}

	private Optional<float[]> lastRmsHiddenForEmbeddingUnguarded(ForwardRequest request, ShardContext context) {
		if (!hasOutputProj)
			return Optional.empty();
		float[] x = getInitialActivation(request);
		x = runLayers(x, request.requestId(), request.startPosition());
		return Optional.of(LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps()));
	}

	@Override
	public boolean isReady() {
		return true;
	}

	/**
	 * Batched prefill forward pass for Phi-3 family models. Processes a window of
	 * new prompt tokens in one call, using GEMM for linear projections and the
	 * extended-RoPE per-token (positions differ; cannot be batched).
	 */
	@Override
	public BatchForwardResult forwardBatch(BatchForwardRequest request, ShardContext context) {
		String id = request.requestId();
		inFlight.enter(id);
		try {
			return forwardBatchUnguarded(request, context);
		} finally {
			inFlight.exit(id);
		}
	}

	private BatchForwardResult forwardBatchUnguarded(BatchForwardRequest request, ShardContext context) {
		long start = System.nanoTime();
		int W = request.windowSize();
		int H = cfg.hiddenDim();

		WindowStepEvent embedEvt = WindowStepEvent.start();
		float[][] x;
		if (hasEmbeddings) {
			x = new float[W][H];
			int actualVocab = tokenEmbd.length / H;
			for (int b = 0; b < W; b++) {
				int tokenId = request.tokenIds()[b];
				tokenId = Math.max(0, Math.min(tokenId, actualVocab - 1));
				System.arraycopy(tokenEmbd, tokenId * H, x[b], 0, H);
			}
		} else {
			x = new float[W][H];
			float[] flat = request.activations();
			for (int b = 0; b < W; b++) System.arraycopy(flat, b * H, x[b], 0, H);
		}
		embedEvt.end(WindowStepEvent.EMBED, W, request.startPosition());

		x = runLayersBatch(x, request.requestId(), request.startPosition());

		if (hasOutputProj) {
			WindowStepEvent headEvt = WindowStepEvent.start();
			float[] lastX = x[W - 1];
			float[] logits = outputProjection(lastX);
			headEvt.end(WindowStepEvent.LM_HEAD, W, request.startPosition());
			return new BatchForwardResult(request.requestId(), null, logits, W, System.nanoTime() - start);
		}

		float[] flat = new float[W * H];
		for (int b = 0; b < W; b++) System.arraycopy(x[b], 0, flat, b * H, H);
		return new BatchForwardResult(request.requestId(), flat, null, W, System.nanoTime() - start);
	}

	@Override
	public MultiDecodeForwardResult forwardMultiDecode(MultiDecodeForwardRequest request, ShardContext context) {
		java.util.List<String> ids = request.requestIds();
		inFlight.enterAll(ids);
		try {
			return forwardMultiDecodeUnguarded(request, context);
		} finally {
			inFlight.exitAll(ids);
		}
	}

	private MultiDecodeForwardResult forwardMultiDecodeUnguarded(MultiDecodeForwardRequest request, ShardContext context) {
		long start = System.nanoTime();
		int N = request.batchSize();
		int H = cfg.hiddenDim();
		var requestIds = request.requestIds();
		int[] positions = request.startPositions();

		float[][] x;
		if (hasEmbeddings && request.isFirstNode()) {
			x = new float[N][H];
			int actualVocab = tokenEmbd.length / H;
			for (int b = 0; b < N; b++) {
				int tokenId = Math.max(0, Math.min(request.tokenIds()[b], actualVocab - 1));
				System.arraycopy(tokenEmbd, tokenId * H, x[b], 0, H);
			}
		} else {
			x = new float[N][H];
			float[] flat = request.activations();
			for (int b = 0; b < N; b++)
				System.arraycopy(flat, b * H, x[b], 0, H);
		}

		x = runLayersMultiDecode(x, requestIds, positions);

		if (hasOutputProj) {
			float[][] logits = outputProjectionBatch(x);
			return new MultiDecodeForwardResult(logits, null, N, System.nanoTime() - start);
		}

		float[] flat = new float[N * H];
		for (int b = 0; b < N; b++)
			System.arraycopy(x[b], 0, flat, b * H, H);
		return new MultiDecodeForwardResult(null, flat, N, System.nanoTime() - start);
	}

	private float[][] runLayersMultiDecode(float[][] x, java.util.List<String> requestIds, int[] positions) {
		int N = x.length;
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();

		SessionKvTensor[][] kCaches = new SessionKvTensor[N][];
		SessionKvTensor[][] vCaches = new SessionKvTensor[N][];
		DeviceKvCache[][] mirrors = new DeviceKvCache[N][];

		NodeKVCacheAdapter a = kvAdapter;
		for (int i = 0; i < N; i++) {
			String requestId = requestIds.get(i);
			int pos = positions[i];

			boolean isNew = !kvCacheK.containsKey(requestId) && kvCacheK.putIfAbsent(requestId, newKLayers(requestId, L)) == null;
			kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));
			SessionKvTensor[] kCache = kvCacheK.get(requestId);
			SessionKvTensor[] vCache = kvCacheV.get(requestId);

			if (isNew && pos > 0 && a != null) {
				for (int li = 0; li < L; li++) {
					int absLayer = startLayer + li;
					final int layerIdx = li;
					a.tryRestore(requestId, absLayer, kvDim).ifPresent(pair ->
							restoreLayer(kCache[layerIdx], vCache[layerIdx], pair, kvDim));
				}
			}

			for (int li = 0; li < L; li++) {
				kCache[li].ensureCapacity(pos);
				vCache[li].ensureCapacity(pos);
			}
			kCaches[i] = kCache;
			vCaches[i] = vCache;
			mirrors[i] = mirrorsFor(requestId);
		}

		BatchWorkspace ws = new BatchWorkspace(N, cfg.hiddenDim(), cfg.intermediateSize(),
				kvDim);

		ResidentBatchDecode.Step step = residentBatch != null ? residentBatch.open(N) : null;
		try {
			for (int li = 0; li < L; li++) {
				SessionKvTensor[] kLayers = new SessionKvTensor[N];
				SessionKvTensor[] vLayers = new SessionKvTensor[N];
				DeviceKvCache[] devLayers = new DeviceKvCache[N];
				boolean onDevice = layerOnDevice(li);
				for (int i = 0; i < N; i++) {
					kLayers[i] = kCaches[i][li];
					vLayers[i] = vCaches[i][li];
					devLayers[i] = GpuAttentionMirror.layer(mirrors[i], li, onDevice);
				}
				if (step == null || !residentBatch.runLayerIfEligible(step, li, x, positions, kLayers, vLayers, devLayers,
						ws.k, ws.v))
					x = transformerLayerMultiDecode(x, li, positions, kLayers, vLayers, ws, devLayers);
			}
		} finally {
			if (step != null)
				step.close();
		}

		if (a != null) {
			for (int i = 0; i < N; i++) {
				int seqLen = positions[i] + 1;
				for (int li = 0; li < L; li++) {
					a.flush(requestIds.get(i), startLayer + li, kCaches[i][li], vCaches[i][li], seqLen);
				}
			}
		}

		return x;
	}

	private float[][] transformerLayerMultiDecode(float[][] x, int li, int[] positions,
			SessionKvTensor[] kCacheLayers, SessionKvTensor[] vCacheLayers, BatchWorkspace ws,
			DeviceKvCache[] mirrors) {
		int N = x.length;
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int I = cfg.intermediateSize();

		for (int b = 0; b < N; b++)
			LlamaTransformerHandler.rmsNormInto(x[b], attnNorm[li], cfg.rmsNormEps(), ws.norm1[b]);

		sgemmQkvInto(li, ws.norm1, ws.q, ws.k, ws.v, H, kvDim, ws, true);

		for (int b = 0; b < N; b++) {
			int pos = positions[b];
			Phi3Rope.ropeExt(ws.q[b], pos, cfg.numHeads(), cfg.headDim(), ropeCfg);
			Phi3Rope.ropeExt(ws.k[b], pos, cfg.numKvHeads(), cfg.headDim(), ropeCfg);
		}

		// Host KV first and always; a device mirror only copies it.
		GpuAttentionMirror g = gpuAttention;
		for (int b = 0; b < N; b++) {
			int pos = positions[b];
			kCacheLayers[b].writeToken(pos, ws.k[b]);
			vCacheLayers[b].writeToken(pos, ws.v[b]);
			if (g != null)
				mirrors[b] = g.append(mirrors[b], pos, ws.k[b], ws.v[b], N);
		}

		if (g == null || !g.attendStreams(mirrors, positions, ws.q, ws.attnOut, layerWindows[li])) {
			for (int b = 0; b < N; b++) {
				int seqLen = positions[b] + 1;
				KvRows kView = kCacheLayers[b].attentionRows(seqLen);
				KvRows vView = vCacheLayers[b].attentionRows(seqLen);
				decodeBatchAttend(ws.q[b], kView, vView, seqLen, ws.attnOut[b], layerWindows[li]);
			}
		}

		sgemmProjInto(wo[li], woQ4Dev, woDev, li, ws.attnOut, ws.attnProj, H, H, true);

		for (int b = 0; b < N; b++)
			for (int d = 0; d < H; d++)
				x[b][d] += ws.attnProj[b][d];

		for (int b = 0; b < N; b++)
			LlamaTransformerHandler.rmsNormInto(x[b], ffnNorm[li], cfg.rmsNormEps(), ws.norm2[b]);

		sgemmGateUpInto(li, ws.norm2, ws.gate, ws.up, I, H, ws, true);

		for (int b = 0; b < N; b++)
			for (int i = 0; i < I; i++)
				ws.hidden[b][i] = LlamaTransformerHandler.silu(ws.gate[b][i]) * ws.up[b][i];

		sgemmProjInto(wDown[li], wDownQ4Dev, wDownDev, li, ws.hidden, ws.ffnOut, H, I, true);

		for (int b = 0; b < N; b++)
			for (int d = 0; d < H; d++)
				x[b][d] += ws.ffnOut[b][d];

		return x;
	}

	/** The LM head of a decode step, one row per request; packed, each row is bit for bit its single-request logits. */
	private float[][] outputProjectionBatch(float[][] x) {
		int N = x.length;
		int H = cfg.hiddenDim();
		float[][] xNorm = new float[N][];
		for (int b = 0; b < N; b++)
			xNorm[b] = LlamaTransformerHandler.rmsNorm(x[b], outputNorm, cfg.rmsNormEps());
		try {
			if (outputProjQ4Dev != null)
				return backend.sgemmDecode(outputProjQ4Dev, xNorm);
			if (outputProjDev != null)
				return backend.sgemm(outputProjDev, xNorm);
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
		}
		int actualVocab = outputProj.length / H;
		float[][] logits = new float[N][];
		for (int b = 0; b < N; b++)
			logits[b] = LlamaTransformerHandler.matVec(outputProj, xNorm[b], actualVocab, H);
		return logits;
	}

	private float[][] runLayersBatch(float[][] x, String requestId, int startPos) {
		int W = x.length;
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();
		int lastPos = startPos + W - 1;

		boolean isNew = !kvCacheK.containsKey(requestId) && kvCacheK.putIfAbsent(requestId, newKLayers(requestId, L)) == null;
		kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));

		SessionKvTensor[] kCache = kvCacheK.get(requestId);
		SessionKvTensor[] vCache = kvCacheV.get(requestId);

		NodeKVCacheAdapter a = kvAdapter;
		if (isNew && startPos > 0 && a != null) {
			for (int li = 0; li < L; li++) {
				int absLayer = startLayer + li;
				final int i = li;
				a.tryRestore(requestId, absLayer, kvDim).ifPresent(pair ->
						restoreLayer(kCache[i], vCache[i], pair, kvDim));
			}
		}

		for (int li = 0; li < L; li++) {
			kCache[li].ensureCapacity(lastPos);
			vCache[li].ensureCapacity(lastPos);
		}

		BatchWorkspace ws = new BatchWorkspace(W, cfg.hiddenDim(), cfg.intermediateSize(),
				kvDim);
		DeviceKvCache[] mirrors = mirrorsFor(requestId);

		PrefillWindowRegion.Window win = openPrefillWindow(W);
		try {
			for (int li = 0; li < L; li++) {
				x = transformerLayerBatch(x, li, startPos, kCache[li], vCache[li], ws,
						GpuAttentionMirror.layer(mirrors, li, layerOnDevice(li)), win);
			}
			if (win != null)
				materializeResidual(win, x, startPos);
		} finally {
			if (win != null)
				win.close();
		}

		if (a != null) {
			int seqLen = lastPos + 1;
			for (int li = 0; li < L; li++) {
				a.flush(requestId, startLayer + li, kCache[li], vCache[li], seqLen);
			}
		}
		return x;
	}

	/** Pre-allocated workspace for Phi-3 batched-prefill layers. Same purpose as
	 *  LlamaTransformerHandler.BatchWorkspace — eliminates per-layer allocation. */
	private static final class BatchWorkspace {
		final float[][] norm1, norm2, q, k, v, attnOut, attnProj, gate, up, hidden, ffnOut;

		BatchWorkspace(int W, int H, int I, int kvDim) {
			norm1    = new float[W][H];
			norm2    = new float[W][H];
			q        = new float[W][H];
			k        = new float[W][kvDim];
			v        = new float[W][kvDim];
			attnOut  = new float[W][H];
			attnProj = new float[W][H];
			gate     = new float[W][I];
			up       = new float[W][I];
			hidden   = new float[W][I];
			ffnOut   = new float[W][H];
		}

		/**
		 * Rows for a fused projection's output ({@code [q; k; v]} or {@code [gate; up]})
		 * before it is split: allocated on first use and reused by every later layer of
		 * this call, so the fused GEMM writes into it instead of a new batch per matmul.
		 */
		private float[][] fused;

		float[][] fused(int rows, int width) {
			if (fused == null || fused.length < rows || fused[0].length < width) {
				int w = fused == null ? width : Math.max(width, fused[0].length);
				fused = new float[rows][w];
			}
			return fused;
		}
	}

	private float[][] transformerLayerBatch(float[][] x, int li, int startPos,
			SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer, BatchWorkspace ws, DeviceKvCache mirror,
			PrefillWindowRegion.Window win) {
		if (win != null && prefillRegion != null && prefillRegion.eligible(li))
			return transformerLayerOnDevice(x, li, startPos, kCacheLayer, vCacheLayer, ws, mirror, win);
		if (win != null)
			materializeResidual(win, x, startPos); // this layer reads the residual on the host
		int W    = x.length;
		int H    = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int I    = cfg.intermediateSize();

		RmsNormEvent normEvt1 = new RmsNormEvent();
		normEvt1.begin();
		for (int b = 0; b < W; b++)
			LlamaTransformerHandler.rmsNormInto(x[b], attnNorm[li], cfg.rmsNormEps(), ws.norm1[b]);
		normEvt1.windowSize = W;
		normEvt1.startPosition = startPos;
		normEvt1.dimension = H;
		normEvt1.commit();

		WindowStepEvent qkvEvt = WindowStepEvent.start();
		sgemmQkvInto(li, ws.norm1, ws.q, ws.k, ws.v, H, kvDim, ws, false);
		qkvEvt.end(WindowStepEvent.PROJECTION, W, startPos);

		RopeEvent ropeEvt = new RopeEvent();
		ropeEvt.begin();
		for (int b = 0; b < W; b++) {
			Phi3Rope.ropeExt(ws.q[b], startPos + b, cfg.numHeads(), cfg.headDim(), ropeCfg);
			Phi3Rope.ropeExt(ws.k[b], startPos + b, cfg.numKvHeads(), cfg.headDim(), ropeCfg);
		}
		ropeEvt.windowSize = W;
		ropeEvt.startPosition = startPos;
		ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
		ropeEvt.commit();

		writeKvAndAttend(startPos, kCacheLayer, vCacheLayer, ws, mirror, W, layerWindows[li]);

		WindowStepEvent woEvt = WindowStepEvent.start();
		sgemmProjInto(wo[li], woQ4Dev, woDev, li, ws.attnOut, ws.attnProj, H, H, false);
		woEvt.end(WindowStepEvent.PROJECTION, W, startPos);

		ResidualAddEvent residEvt1 = new ResidualAddEvent();
		residEvt1.begin();
		for (int b = 0; b < W; b++) for (int d = 0; d < H; d++) x[b][d] += ws.attnProj[b][d];
		residEvt1.windowSize = W;
		residEvt1.startPosition = startPos;
		residEvt1.dimension = H;
		residEvt1.commit();

		RmsNormEvent normEvt2 = new RmsNormEvent();
		normEvt2.begin();
		for (int b = 0; b < W; b++)
			LlamaTransformerHandler.rmsNormInto(x[b], ffnNorm[li], cfg.rmsNormEps(), ws.norm2[b]);
		normEvt2.windowSize = W;
		normEvt2.startPosition = startPos;
		normEvt2.dimension = H;
		normEvt2.commit();

		WindowStepEvent gateUpEvt = WindowStepEvent.start();
		sgemmGateUpInto(li, ws.norm2, ws.gate, ws.up, I, H, ws, false);
		gateUpEvt.end(WindowStepEvent.PROJECTION, W, startPos);

		SwiGluEvent swigluEvt = new SwiGluEvent();
		swigluEvt.begin();
		for (int b = 0; b < W; b++)
			for (int i = 0; i < I; i++) ws.hidden[b][i] = LlamaTransformerHandler.silu(ws.gate[b][i]) * ws.up[b][i];
		swigluEvt.windowSize = W;
		swigluEvt.startPosition = startPos;
		swigluEvt.dimension = I;
		swigluEvt.commit();

		WindowStepEvent downEvt = WindowStepEvent.start();
		sgemmProjInto(wDown[li], wDownQ4Dev, wDownDev, li, ws.hidden, ws.ffnOut, H, I, false);
		downEvt.end(WindowStepEvent.PROJECTION, W, startPos);

		ResidualAddEvent residEvt2 = new ResidualAddEvent();
		residEvt2.begin();
		for (int b = 0; b < W; b++) for (int d = 0; d < H; d++) x[b][d] += ws.ffnOut[b][d];
		residEvt2.windowSize = W;
		residEvt2.startPosition = startPos;
		residEvt2.dimension = H;
		residEvt2.commit();
		return x;
	}

	/**
	 * The window's KV write and attention, shared by the host and device-region window
	 * paths: host KV first and always, then the device mirror as one copy per tensor, then
	 * attention on the kernel when the mirror is readable and on the CPU otherwise.
	 */
	private void writeKvAndAttend(int startPos, SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer,
			BatchWorkspace ws, DeviceKvCache mirror, int W, int window) {
		GpuAttentionMirror g = gpuAttention;
		WindowStepEvent kvEvt = WindowStepEvent.start();
		for (int b = 0; b < W; b++) {
			kCacheLayer.writeToken(startPos + b, ws.k[b]);
			vCacheLayer.writeToken(startPos + b, ws.v[b]);
		}
		if (g != null)
			mirror = g.appendWindow(mirror, startPos, ws.k, ws.v, W);
		kvEvt.end(WindowStepEvent.KV_WRITE, W, startPos);

		AttentionEvent attnEvt = new AttentionEvent();
		attnEvt.begin();
		if (g == null || !g.attendWindow(mirror, startPos, ws.q, ws.attnOut, window)) {
			KvRows kView = kCacheLayer.attentionRows(startPos + W);
			KvRows vView = vCacheLayer.attentionRows(startPos + W);
			GqaWindowAttention.attend(ws.q, kView, vView, startPos, W, ws.attnOut, cfg.numHeads(), cfg.headDim(),
					cfg.gqaRatio(), cfg.kvDim(), window);
		}
		attnEvt.windowSize = W;
		attnEvt.startPosition = startPos;
		attnEvt.contextLength = startPos + W;
		attnEvt.commit();
	}

	/** Takes a prefill-window region window for {@code W} rows, or null for the host path. */
	private PrefillWindowRegion.Window openPrefillWindow(int W) {
		PrefillWindowRegion region = prefillRegion;
		if (region == null || W <= PrefillWindowRegion.MAX_HOST_WINDOW)
			return null;
		try {
			return region.open(W);
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnPrefillRegionFellBackOnce();
			return null;
		}
	}

	/**
	 * {@link #transformerLayerBatch} through the prefill-window device region. The whole
	 * layer runs on the device when attention can (see
	 * {@link PrefillWindowRegion.Window#runLayer}); otherwise the region returns Q, K and V
	 * (rotated when RoPE runs on the device), the KV write and attention run here as on
	 * the host path, and the region finishes the layer. The host KV tensors are written
	 * from the region's K and V rows before the mirror's watermark covers the window, so
	 * the mirror stays a copy of them. The residual stays on the device between layers;
	 * the window loop takes it back at the end. Running out of device memory in the
	 * region redoes the layer on the host path from the layer's input, which the region
	 * hands back.
	 */
	private float[][] transformerLayerOnDevice(float[][] x, int li, int startPos, SessionKvTensor kCacheLayer,
			SessionKvTensor vCacheLayer, BatchWorkspace ws, DeviceKvCache mirror, PrefillWindowRegion.Window win) {
		int W = x.length;
		ropeCfg.requirePosition(startPos + W - 1); // fail closed before any device work, as the host rotation does
		WindowStepEvent devEvt = WindowStepEvent.start();
		boolean whole;
		try {
			whole = win.runLayer(li, x, startPos, mirror, ws.q, ws.k, ws.v, kCacheLayer, vCacheLayer);
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnPrefillRegionFellBackOnce();
			win.recoverLayerInput(x);
			return transformerLayerBatch(x, li, startPos, kCacheLayer, vCacheLayer, ws, mirror, null);
		}
		devEvt.end(WindowStepEvent.DEVICE_LAYER, W, startPos);

		if (whole) {
			// The region wrote the window's K and V into the host tensors itself.
			WindowStepEvent kvEvt = WindowStepEvent.start();
			mirror.markWritten(startPos, W);
			kvEvt.end(WindowStepEvent.KV_WRITE, W, startPos);
			return x;
		}

		if (!prefillRegion.ropeOnDevice()) {
			RopeEvent ropeEvt = new RopeEvent();
			ropeEvt.begin();
			for (int b = 0; b < W; b++) {
				Phi3Rope.ropeExt(ws.q[b], startPos + b, cfg.numHeads(), cfg.headDim(), ropeCfg);
				Phi3Rope.ropeExt(ws.k[b], startPos + b, cfg.numKvHeads(), cfg.headDim(), ropeCfg);
			}
			ropeEvt.windowSize = W;
			ropeEvt.startPosition = startPos;
			ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
			ropeEvt.commit();
		}

		writeKvAndAttend(startPos, kCacheLayer, vCacheLayer, ws, mirror != null && mirror.live() ? mirror : null, W,
				layerWindows[li]);

		WindowStepEvent finishEvt = WindowStepEvent.start();
		try {
			win.finishLayer(li, ws.attnOut, x);
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnPrefillRegionFellBackOnce();
			win.recoverLayerInput(x);
			return transformerLayerBatch(x, li, startPos, kCacheLayer, vCacheLayer, ws, mirror, null);
		}
		finishEvt.end(WindowStepEvent.DEVICE_LAYER, W, startPos);
		return x;
	}

	/**
	 * Takes the window's residual back from the prefill-window region (a no-op when the
	 * host rows are current), inside a {@code juno.WindowStep} {@code device_layer} span
	 * so the download is attributed to the region rather than left outside every span.
	 */
	private static void materializeResidual(PrefillWindowRegion.Window win, float[][] x, int startPos) {
		WindowStepEvent evt = WindowStepEvent.start();
		win.materializeResidual(x);
		evt.end(WindowStepEvent.DEVICE_LAYER, x.length, startPos);
	}

	private void warnPrefillRegionFellBackOnce() {
		if (prefillRegionFallbackWarned.compareAndSet(false, true))
			log.warning("Phi-3: out of device memory in the prefill-window device region - this window's layer runs"
					+ " on the host path between device matmuls. Lower --gpu-layers to leave the region room.");
	}

	/** A decode batch's attention for one request: {@link GqaMath#attendPooledAsSerial}, its single-request decode's bits. */
	private void decodeBatchAttend(float[] q, KvRows kCache, KvRows vCache, int seqLen, float[] out, int window) {
		GqaMath.attendPooledAsSerial(q, kCache, vCache, seqLen, out, cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(),
				cfg.kvDim(), window);
	}

	/**
	 * Fused QKV: one Q4 GEMM into the workspace's fused rows + host slice, else three FP16/CPU row-range GEMMs;
	 * on the CPU when the device runs out of memory.
	 */
	private void sgemmQkvInto(int li, float[][] X, float[][] Q, float[][] K, float[][] V, int H, int kvDim,
			BatchWorkspace ws, boolean decodeBatch) {
		if (attnQkvQ4Dev != null && attnQkvQ4Dev[li] != null) {
			try {
				float[][] qkv = ws.fused(X.length, H + 2 * kvDim);
				backend.sgemmInto(attnQkvQ4Dev[li], X, qkv);
				for (int b = 0; b < X.length; b++) {
					System.arraycopy(qkv[b], 0, Q[b], 0, H);
					System.arraycopy(qkv[b], H, K[b], 0, kvDim);
					System.arraycopy(qkv[b], H + kvDim, V[b], 0, kvDim);
				}
				return;
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		sgemmFusedInto(attnQkv[li], attnQDev != null ? attnQDev[li] : null, X, Q, 0, H, H, decodeBatch);
		sgemmFusedInto(attnQkv[li], attnKDev != null ? attnKDev[li] : null, X, K, H, H + kvDim, H, decodeBatch);
		sgemmFusedInto(attnQkv[li], attnVDev != null ? attnVDev[li] : null, X, V, H + kvDim, H + 2 * kvDim, H,
				decodeBatch);
	}

	/**
	 * Fused gate_up: one Q4 GEMM into the workspace's fused rows + host slice, else two FP16/CPU row-range GEMMs;
	 * on the CPU when the device runs out of memory.
	 */
	private void sgemmGateUpInto(int li, float[][] X, float[][] gate, float[][] up, int I, int H, BatchWorkspace ws,
			boolean decodeBatch) {
		if (ffnGateUpQ4Dev != null && ffnGateUpQ4Dev[li] != null) {
			try {
				float[][] gu = ws.fused(X.length, 2 * I);
				backend.sgemmInto(ffnGateUpQ4Dev[li], X, gu);
				for (int b = 0; b < X.length; b++) {
					System.arraycopy(gu[b], 0, gate[b], 0, I);
					System.arraycopy(gu[b], I, up[b], 0, I);
				}
				return;
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		sgemmFusedInto(ffnGateUp[li], ffnGateDev != null ? ffnGateDev[li] : null, X, gate, 0, I, H, decodeBatch);
		sgemmFusedInto(ffnGateUp[li], ffnUpDev != null ? ffnUpDev[li] : null, X, up, I, 2 * I, H, decodeBatch);
	}

	private void sgemmProjInto(GgufReader.QuantizedTensor quant, DeviceQ4KMatrix[] q4, DeviceHalfMatrix[] half,
			int li, float[][] X, float[][] Y, int rows, int cols, boolean decodeBatch) {
		if (q4 != null && q4[li] != null) {
			try {
				backend.sgemmInto(q4[li], X, Y);
				return;
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		sgemmFusedInto(quant, half != null ? half[li] : null, X, Y, 0, rows, cols, decodeBatch);
	}

	/**
	 * Zero-allocation sgemmFused: writes into pre-allocated rows Y[b]. With {@code decodeBatch} ({@code X} holds one
	 * row per request of a decode step), where the CPU integer kernels run, each row is computed by
	 * {@link CpuIntegerDecodeBatch}, bit for bit the single-request decode's, so a request's output does not depend on
	 * what else is in its batch.
	 */
	private void sgemmFusedInto(GgufReader.QuantizedTensor quant, DeviceHalfMatrix half,
			float[][] X, float[][] Y, int rowStart, int rowEnd, int cols, boolean decodeBatch) {
		if (half != null) {
			try {
				backend.sgemmInto(half, X, Y);
				return;
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		if (decodeBatch && CpuKernelSelection.integerMatVec(quant.type())) {
			CpuIntegerDecodeBatch.matmulInto(quant, X, Y, rowStart, rowEnd, cols);
			return;
		}
		if (CpuKernelSelection.integerGemm(quant.type(), cols)) {
			CpuIntegerGemm.sgemmInto(quant, X, Y, rowStart, rowEnd, cols);
			return;
		}
		for (int b = 0; b < X.length; b++)
			LlamaTransformerHandler.matVecInto(quant, X[b], Y[b], rowStart, rowEnd, cols);
	}

	// ── Transformer forward pass ──────────────────────────────────────────────

	private float[] getInitialActivation(ForwardRequest request) {
		if (hasEmbeddings) {
			int[] tokenIds = request.tokenIds();
			int tokenId = tokenIds[tokenIds.length - 1];
			// Clamp to actual embedding table size, not cfg.vocabSize() which may
			// be the arch-metadata base count (e.g. 32000 for phi3) rather than the
			// full tokenizer count (e.g. 32064 including special tokens).
			int actualVocab = tokenEmbd.length / cfg.hiddenDim();
			tokenId = Math.max(0, Math.min(tokenId, actualVocab - 1));
			float[] x = new float[cfg.hiddenDim()];
			System.arraycopy(tokenEmbd, tokenId * cfg.hiddenDim(), x, 0, cfg.hiddenDim());
			return x;
		} else {
			float[] x = new float[request.activations().length];
			System.arraycopy(request.activations(), 0, x, 0, x.length);
			return x;
		}
	}

	private float[] runLayers(float[] x, String requestId, int pos) {
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();

		// Lazy initial allocation — 64 slots, grows on demand to avoid OOM.
		// phi-3.5-mini: eager 2048 slots = 554 MB per request; lazy = 17 MB initially.
		boolean isNew = !kvCacheK.containsKey(requestId) && kvCacheK.putIfAbsent(requestId, newKLayers(requestId, L)) == null;
		kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));

		SessionKvTensor[] kCache = kvCacheK.get(requestId);
		SessionKvTensor[] vCache = kvCacheV.get(requestId);

		NodeKVCacheAdapter a = kvAdapter;
		if (isNew && pos > 0 && a != null) {
			for (int li = 0; li < L; li++) {
				int absLayer = startLayer + li;
				final int i = li;
				a.tryRestore(requestId, absLayer, kvDim).ifPresent(pair ->
						restoreLayer(kCache[i], vCache[i], pair, kvDim));
			}
		}

		for (int li = 0; li < L; li++) {
			kCache[li].ensureCapacity(pos);
			vCache[li].ensureCapacity(pos);
		}

		DeviceKvCache[] mirrors = mirrorsFor(requestId);
		ResidentQkvPath region = residentQkv;
		if (region != null)
			ropeCfg.requirePosition(pos); // fail closed before any device work, as the host rotation does
		// One device region for the whole token: a layer the region runs whole leaves
		// its output there, and the next layer reads it without an upload.
		try (ResidentQkvPath.Lease lease = region != null ? region.lease() : null) {
			for (int li = 0; li < L; li++)
				x = transformerLayer(x, li, pos, kCache[li], vCache[li],
						GpuAttentionMirror.layer(mirrors, li, layerOnDevice(li)), region, lease);
		}
		if (region != null && region.ownsResult(x))
			x = x.clone(); // the region's row is overwritten by this thread's next call
		if (x == decodeScratch.get().resid)
			x = x.clone(); // the decode scratch is overwritten by this thread's next token

		if (a != null) {
			int seqLen = pos + 1;
			for (int li = 0; li < L; li++) {
				a.flush(requestId, startLayer + li, kCache[li], vCache[li], seqLen);
			}
		}

		return x;
	}

	/**
	 * Wire the {@link NodeKVCacheAdapter} that bridges this handler's in-process
	 * KV arrays with the cluster-level {@link cab.ml.juno.kvcache.KVCacheManager}.
	 *
	 * @param adapter the adapter to use, or {@code null} to disable managed eviction
	 */
	public void setKvAdapter(NodeKVCacheAdapter adapter) {
		this.kvAdapter = adapter;
		if (adapter != null)
			adapter.manager().pagedArena().ifPresent(kvLayout::bindSharedArena);
	}

	/**
	 * Evict all KV state for the given request from the local in-process map
	 * and from the {@link NodeKVCacheAdapter}'s GPU/CPU levels (if wired).
	 *
	 * @param requestId the request or session identifier
	 */
	@Override
	public int contextLimit() {
		return Math.min(DenseKvTensor.MAX_SEQ_LEN, ropeCfg.positionLimit());
	}

	@Override
	public void shiftKv(String requestId, int seqLen, int keep, int discard) {
		String id = requestId;
		inFlight.enter(id);
		try {
			shiftKvUnguarded(requestId, seqLen, keep, discard);
		} finally {
			inFlight.exit(id);
		}
	}

	private void shiftKvUnguarded(String requestId, int seqLen, int keep, int discard) {
		RopeShift rope = Phi3Rope.shift(cfg.headDim(), ropeCfg);
		HandlerContextShift.shiftHost(kvCacheK, kvCacheV, requestId, seqLen, keep, discard, rope, cfg.numKvHeads());
		GpuAttentionMirror g = gpuAttention;
		if (g != null)
			HandlerContextShift.shiftMirrors("Phi-3", g.existing(requestId), kvCacheK.get(requestId),
					kvCacheV.get(requestId), seqLen, keep, discard, rope, cfg.numKvHeads());
		NodeKVCacheAdapter a = kvAdapter;
		if (a != null)
			a.evict(requestId);
	}

	/** Package-private for testing: the request's host K (index 0) and V (index 1) layers, or null. */
	SessionKvTensor[][] hostKv(String requestId) {
		SessionKvTensor[] k = kvCacheK.get(requestId);
		return k == null ? null : new SessionKvTensor[][] { k, kvCacheV.get(requestId) };
	}

	/** Package-private for testing: each layer's device-mirror watermark, -1 where closed; null without mirrors. */
	int[] deviceKvWatermarks(String requestId) {
		GpuAttentionMirror g = gpuAttention;
		return g == null ? null : g.watermarks(requestId);
	}

	/** Package-private for testing: retire the request's device mirrors, so it attends on the host. */
	void retireDeviceKv(String requestId) {
		GpuAttentionMirror g = gpuAttention;
		if (g != null)
			g.retire(requestId);
	}


	@Override
	public void reserveKv(String requestId, int positions) {
		kvLayout.reserve(requestId, positions, kvCacheK.get(requestId), kvCacheV.get(requestId));
	}

	@Override
	public long hostKvBytes(String requestId) {
		return SessionKvLayout.heapBytes(kvCacheK.get(requestId)) + SessionKvLayout.heapBytes(kvCacheV.get(requestId));
	}

	@Override
	public void evict(String requestId) {
		kvLayout.forget(requestId);
		SessionKvTensor[] k = kvCacheK.remove(requestId);
		SessionKvTensor[] v = kvCacheV.remove(requestId);
		if (inFlight.idle(requestId)) {
			// The next request takes them instead of allocating (see InFlightRequests).
			kvLayout.retireKLayers(k);
			kvLayout.retireVLayers(v);
		} else {
			SessionKvLayout.releaseLayers(k);
			SessionKvLayout.releaseLayers(v);
		}
		GpuAttentionMirror g = gpuAttention;
		if (g != null)
			g.evict(requestId);
		NodeKVCacheAdapter a = kvAdapter;
		if (a != null) {
			a.evict(requestId);
		}
	}

	/**
	 * Host rows through {@link HandlerKvShare}; with GPU attention, the shared rows are copied into the new
	 * request's device mirror on the layers that attend there, so the request skips the prefix on the device too.
	 */
	@Override
	public boolean shareKvPrefix(String fromId, String toId, int len) {
		if (!supportsKvPrefixSharing() || !HandlerKvShare.shareHost(kvCacheK, kvCacheV, kvLayout, fromId, toId, len))
			return false;
		GpuAttentionMirror g = gpuAttention;
		if (g != null) {
			g.evict(toId);
			HandlerKvShare.uploadMirrors("Phi-3", g.layersFor(toId), kvCacheK.get(toId), kvCacheV.get(toId), len,
					this::layerOnDevice);
		}
		return true;
	}

	@Override
	public long saveKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		return HandlerKvSnapshot.save("Phi-3", kvCacheK, kvCacheV, requestId, stamp, file);
	}

	/**
	 * Host rows from the file through {@link HandlerKvSnapshot}; with GPU attention, copied into the request's device
	 * mirror on the layers that attend there, as a shared prefix is. The KV adapter's copy of the request, if any, is
	 * dropped: the next forward pass flushes every row to it again.
	 */
	@Override
	public long restoreKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		GpuAttentionMirror g = gpuAttention;
		HandlerKvSnapshot.requireReproducible("Phi-3", kvLayout, g != null ? g.formats() : null);
		HandlerKvSnapshot.Restored r = HandlerKvSnapshot.read(kvLayout, endLayer - startLayer, requestId, stamp, file);
		HandlerKvSnapshot.install(kvCacheK, kvCacheV, requestId, r);
		if (g != null) {
			g.evict(requestId);
			HandlerKvShare.uploadMirrors("Phi-3", g.layersFor(requestId), r.k(), r.v(), stamp.positions(),
					this::layerOnDevice);
		}
		NodeKVCacheAdapter a = kvAdapter;
		if (a != null)
			a.evict(requestId);
		return r.bytes();
	}

	@Override
	public PagedKvArena pagedKvArena() {
		return HandlerKvShare.pagedArena(kvLayout);
	}

	@Override
	public long hostKvBytesPerToken() {
		return HandlerKvShare.bytesPerToken(kvLayout, endLayer - startLayer);
	}

	@Override
	public boolean supportsKvPrefixSharing() {
		return HandlerKvShare.supported(kvLayout, gpuAttention != null ? gpuAttention.formats() : null, kvAdapter);
	}


	private SessionKvTensor[] newKLayers(String requestId, int L) {
		return kvLayout.newKLayers(requestId, L);
	}

	private SessionKvTensor[] newVLayers(String requestId, int L) {
		return kvLayout.newVLayers(requestId, L);
	}

	private void restoreLayer(SessionKvTensor k, SessionKvTensor v, NodeKVCacheAdapter.KvPair pair, int kvDim) {
		int seqLen = pair.k().length / kvDim;
		k.loadFloatPrefix(pair.k(), seqLen);
		v.loadFloatPrefix(pair.v(), seqLen);
	}

	int kvCacheAllocatedSlots(String requestId) {
		SessionKvTensor[] k = kvCacheK.get(requestId);
		return (k == null || k.length == 0) ? 0 : k[0].capacityTokens();
	}

	private float[] transformerLayer(float[] x, int li, int pos,
			SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer, DeviceKvCache mirror, ResidentQkvPath region,
			ResidentQkvPath.Lease lease) {
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		GpuAttentionMirror g = gpuAttention;

		// ── Attention sub-layer ───────────────────────────────────────────────
		// The device region runs norm, the fused projection and RoPE, and with a mirror
		// it can attend through, the KV append, attention and the rest of the layer; its
		// arrays belong to this thread's region until its next call.
		float[] q;
		float[] k;
		float[] v;
		float[] attnOut = null;
		ResidentQkvPath.Output resident = null;
		if (region != null && region.eligible(li)) {
			DeviceKvCache regionKv = null;
			if (g != null && region.attendsOnDevice() && mirror != null && mirror.readableThrough(pos)) {
				// Grown here, not inside the region; null once retired for running out of device memory.
				regionKv = g.reserve(mirror, pos);
				mirror = regionKv;
			}
			resident = region.run(li, x, pos, regionKv, lease);
		}
		if (resident != null) {
			q = resident.q;
			k = resident.k;
			v = resident.v;
			if (resident.attended)
				attnOut = resident.attn;
		} else {
			CpuDecodeScratch ds = decodeScratch.get();
			float[] xNorm = LlamaTransformerHandler.rmsNormIntoReturn(x, attnNorm[li], cfg.rmsNormEps(), ds.xNorm);
			if (attnQkvQ4Dev != null && attnQkvQ4Dev[li] != null) {
				q = ds.q;
				k = ds.k;
				v = ds.v;
				projectFusedQ4(attnQkv[li], attnQkvQ4Dev[li], xNorm, q, H, k, kvDim, v, kvDim);
			} else {
				q = matVecFusedInto(attnQkv[li], attnQDev != null ? attnQDev[li] : null, xNorm, ds.q, 0, H, H);
				k = matVecFusedInto(attnQkv[li], attnKDev != null ? attnKDev[li] : null, xNorm, ds.k, H, H + kvDim, H);
				v = matVecFusedInto(attnQkv[li], attnVDev != null ? attnVDev[li] : null, xNorm, ds.v, H + kvDim,
						H + 2 * kvDim, H);
			}
			Phi3Rope.ropeExt(q, pos, cfg.numHeads(), cfg.headDim(), ropeCfg);
			Phi3Rope.ropeExt(k, pos, cfg.numKvHeads(), cfg.headDim(), ropeCfg);
		}

		// Host KV first and always; a device mirror only copies it.
		kCacheLayer.writeToken(pos, k);
		vCacheLayer.writeToken(pos, v);
		if (attnOut != null) {
			// The region already cast the row into the mirror; it becomes readable now
			// that the host tensors hold it too.
			mirror.markWritten(pos, 1);
			if (resident.layerDone)
				return resident.layer; // the region ran the rest of the layer as well
		} else if (g != null) {
			mirror = g.append(mirror, pos, k, v, 1);
		}

		int seqLen = pos + 1;
		CpuDecodeScratch ds = decodeScratch.get();
		if (attnOut == null && g != null) {
			if (g.attendOne(mirror, pos, q, ds.attnOut, layerWindows[li]))
				attnOut = ds.attnOut;
		}
		if (attnOut == null) {
			KvRows kView = kCacheLayer.attentionRows(seqLen);
			KvRows vView = vCacheLayer.attentionRows(seqLen);
			GqaMath.attend(q, kView, vView, seqLen, ds.attnOut, ds.scores(seqLen), cfg.numHeads(), cfg.headDim(),
					cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
			attnOut = ds.attnOut;
		}
		float[] attnProj = matVecProjInto(wo[li],
				woQ4Dev != null ? woQ4Dev[li] : null,
				woDev != null ? woDev[li] : null,
				attnOut, ds.attnProj, H, H);
		// The residual stream lives in the scratch: x2 overwrites this layer's input
		// once that input has been read.
		float[] x2 = ds.resid;
		for (int i = 0; i < H; i++)
			x2[i] = x[i] + attnProj[i];

		// ── FFN sub-layer ─────────────────────────────────────────────────────
		float[] xNorm2 = LlamaTransformerHandler.rmsNormIntoReturn(x2, ffnNorm[li], cfg.rmsNormEps(), ds.xNorm);
		float[] ffnOut = ffn(xNorm2, li, ds);
		for (int i = 0; i < H; i++)
			x2[i] += ffnOut[i];
		return x2;
	}

	/**
	 * SwiGLU: silu(gate(x)) * up(x) → down.
	 *
	 * Gate and up are fused in ffnGateUp; row ranges split them at call-time
	 * (or one Q4 GEMV + host slice when packed residency is active).
	 * ffnGateUp rows: [0, I) → gate projection (SiLU input) [I, 2I) → up projection
	 */
	private float[] ffn(float[] x, int li, CpuDecodeScratch ds) {
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		float[] gate;
		float[] up;
		if (ffnGateUpQ4Dev != null && ffnGateUpQ4Dev[li] != null) {
			gate = ds.gate;
			up = ds.up;
			projectFusedQ4(ffnGateUp[li], ffnGateUpQ4Dev[li], x, gate, I, up, I, null, 0);
		} else {
			gate = matVecFusedInto(ffnGateUp[li], ffnGateDev != null ? ffnGateDev[li] : null, x, ds.gate, 0, I, H);
			up = matVecFusedInto(ffnGateUp[li], ffnUpDev != null ? ffnUpDev[li] : null, x, ds.up, I, 2 * I, H);
		}
		float[] hidden = ds.hidden;
		for (int i = 0; i < I; i++)
			hidden[i] = LlamaTransformerHandler.silu(gate[i]) * up[i];
		return matVecProjInto(wDown[li],
				wDownQ4Dev != null ? wDownQ4Dev[li] : null,
				wDownDev != null ? wDownDev[li] : null,
				hidden, ds.ffnOut, H, I);
	}

	private float[] outputProjection(float[] x) {
		float[] xNorm = LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps());
		if (outputProjQ4Dev != null || outputProjDev != null) {
			try {
				return outputProjQ4Dev != null ? backend.sgemv(outputProjQ4Dev, xNorm) : backend.sgemv(outputProjDev, xNorm);
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		// Use actual tensor dimensions, not cfg.vocabSize(). For phi3,
		// cfg.vocabSize() may be the arch-metadata base count (32000) while
		// outputProj.length encodes the full tokenizer vocab (32064), so using
		// cfg.vocabSize() would omit the special-token logits including EOS.
		int actualVocab = outputProj.length / cfg.hiddenDim();
		return LlamaTransformerHandler.matVec(outputProj, xNorm, actualVocab, cfg.hiddenDim());
	}
}
