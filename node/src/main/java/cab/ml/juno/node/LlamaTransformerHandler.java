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

import java.lang.foreign.MemorySegment;
import java.io.IOException;
import java.nio.file.Path;
import java.util.concurrent.ConcurrentHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KvRows;
import cab.ml.juno.kvcache.KvSessionStamp;
import cab.ml.juno.kvcache.PagedKvArena;
import cab.ml.juno.kvcache.SessionKvLayout;
import cab.ml.juno.kvcache.SessionKvTensor;

/**
 * LLaMA-family transformer forward pass with a pluggable {@link MatVec}.
 *
 * <p>
 * Handles the dense LLaMA-family architectures listed in
 * {@link LlamaFamilyArchitectures} (LLaMA 2/3, TinyLlama, Mistral, Qwen2).
 * {@link ForwardPassHandlerLoader} routes every other architecture to its own
 * handler or rejects it; this class has no Gemma-style GeGLU, embedding scaling
 * or sliding-window attention. The transformer math (RMS norm, RoPE, GQA,
 * SwiGLU FFN) is identical regardless of the backend. Swapping {@link CpuMatVec} for
 * {@link CudaMatVec} moves all matrix multiplies from CPU threads to
 * cublasSgemv on a GPU.
 *
 * Each node in the cluster owns a contiguous shard of transformer layers.
 * ShardContext tells this handler: hasEmbeddings → run token embedding lookup
 * before layer 0 startLayer..endLayer → which layers to execute
 * hasOutputProjection → run RMS norm + output projection after last layer
 *
 * KV cache: dual path via {@link SessionKvLayout} — dense under
 * {@code --schedule static}, paged under {@code continuous}; CPU attention reads
 * either in place ({@link cab.ml.juno.kvcache.KvRows}).
 * {@link ConcurrentHashMap} allows distinct requestIds to allocate and evict
 * concurrently on one node.
 *
 * Thread safety: Each request uses an isolated KV cache entry keyed by
 * requestId. Multiple threads may call forward() concurrently for distinct
 * requestIds.
 *
 * Math primitives used: - RMS normalisation (rmsNorm) - Matrix–vector multiply
 * (matVec) — A[rows,cols] × x[cols] → y[rows] - Rotary position embeddings
 * (rope) - Grouped-query attention (gqa) - SwiGLU feed-forward network (ffn) -
 * Softmax (inplace, over a slice)
 *
 * All primitives are pure Java — no JNI, no GPU, no external dependencies. A
 * future CudaMatVecBackend routes matVec calls to cublasSgemv on a GPU.
 */
public final class LlamaTransformerHandler implements ForwardPassHandler {

	private static final Logger log = Logger.getLogger(LlamaTransformerHandler.class.getName());

	// ── Loaded weights ────────────────────────────────────────────────────────

	private final LlamaConfig cfg;
	/** Q/K pair layout this file's weights were converted for; see {@link RopePairing}. */
	private final RopePairing ropePairing;
	private final int startLayer;
	private final int endLayer;
	private final boolean hasEmbeddings;
	private final boolean hasOutputProj;

	// Embedding + output weights (null if this shard doesn't have them)
	private final float[] tokenEmbd; // [vocabSize × hiddenDim] – first node only; kept as float[] for O(1) embedding
										// lookup
	private final float[] outputNorm; // [hiddenDim] – last node only; tiny, kept as float[]
	private final GgufReader.QuantizedTensor outputProj; // [vocabSize × hiddenDim] – last node only; raw bytes,
															// dequantised lazily per-block

	// Per-layer weights stored as raw quantised bytes (dequantised one block at a
	// time inside matVec — never materialised as a full float[] array).
	// This gives 6–8× lower VRAM vs eager float[][], enabling all-layer
	// tensor-parallel loads.
	private final float[][] attnNorm; // [L][hiddenDim] — tiny F32 scalars, kept as float[]
	private final float[][] ffnNorm; // [L][hiddenDim] — tiny F32 scalars, kept as float[]
	private final GgufReader.QuantizedTensor[] wq; // [L][hiddenDim × hiddenDim]
	private final GgufReader.QuantizedTensor[] wk; // [L][kvDim × hiddenDim]
	private final GgufReader.QuantizedTensor[] wv; // [L][kvDim × hiddenDim]
	private final GgufReader.QuantizedTensor[] wo; // [L][hiddenDim × hiddenDim]
	private final GgufReader.QuantizedTensor[] wGate; // [L][intermediateSize × hiddenDim]
	private final GgufReader.QuantizedTensor[] wUp; // [L][intermediateSize × hiddenDim]
	private final GgufReader.QuantizedTensor[] wDown; // [L][hiddenDim × intermediateSize]

	/** Optional Q/K/V attention biases (Qwen2+). Null when the GGUF has no bias tensors. */
	private final float[][] bq; // [L][hiddenDim]
	private final float[][] bk; // [L][kvDim]
	private final float[][] bv; // [L][kvDim]

	/** Per local layer: its attention window ({@link SlidingWindow}), 0 for none. */
	private final int[] layerWindows;

	// Per-request KV cache — lazily allocated and grown on demand.
	private final Map<String, SessionKvTensor[]> kvCacheK = new ConcurrentHashMap<>();
	private final Map<String, SessionKvTensor[]> kvCacheV = new ConcurrentHashMap<>();
	private final SessionKvLayout kvLayout;
	/** Passes running per request, so evict reuses a request's KV tensors only once none is. */
	private final InFlightRequests inFlight = new InFlightRequests();

	// Device-resident KV mirror for the GPU-resident attention path (--gpu-attention).
	// Dual-write alongside kvCacheK/V above, not a replacement — null entries when the
	// flag is off or no CUDA backend is present. Lazily allocated per request, same
	// lifecycle as kvCacheK/V (freed in evict()).
	private final Map<String, DeviceKvCache[]> kvCacheDev = new ConcurrentHashMap<>();

	// ── MatVec backend (CPU or CUDA) ─────────────────────────────────────────
	private final MatVec backend;
	private final DeviceMatVecFallback matVecFallback = new DeviceMatVecFallback("Llama");

	// ── Device-resident weight matrices (non-null only when backend is CudaMatVec) ──
	// Weights are dequantized to float32 once, converted to FP16, and uploaded to GPU
	// so every forward pass avoids per-call H2D weight transfers (~half the VRAM of FP32).
	// null on all arrays when backend == CpuMatVec (default CPU path). Mutable so OOM
	// during upload can clear GPU path and so {@link #releaseGpuResources()} can free VRAM.
	private DeviceHalfMatrix[] wqDev;
	private DeviceHalfMatrix[] wkDev;
	private DeviceHalfMatrix[] wvDev;
	private DeviceHalfMatrix[] woDev;
	private DeviceHalfMatrix[] wGateDev;
	private DeviceHalfMatrix[] wUpDev;
	private DeviceHalfMatrix[] wDownDev;
	private DeviceHalfMatrix outputProjDev;

	// FP32 resident alternatives — used when the backend reports !supportsHalfResident()
	// (e.g. ROCm on gfx1010/gfx1011 where rocblas_hssgemv_strided_batched is absent).
	// Exactly one of (wqDev / wqDevFp32) is non-null when the GPU path is active.
	private DeviceFloatMatrix[] wqDevFp32;
	private DeviceFloatMatrix[] wkDevFp32;
	private DeviceFloatMatrix[] wvDevFp32;
	private DeviceFloatMatrix[] woDevFp32;
	private DeviceFloatMatrix[] wGateDevFp32;
	private DeviceFloatMatrix[] wUpDevFp32;
	private DeviceFloatMatrix[] wDownDevFp32;
	private DeviceFloatMatrix   outputProjDevFp32;

	// Q4_K packed resident — used when --mmq is on/auto and the CUDA fused kernel loads.
	// Prefer over FP16 for type-12 tensors; non-Q4_K projections stay on the FP16 path.
	private DeviceQ4KMatrix[] wqQ4Dev;
	private DeviceQ4KMatrix[] wkQ4Dev;
	private DeviceQ4KMatrix[] wvQ4Dev;
	private DeviceQ4KMatrix[] woQ4Dev;
	private DeviceQ4KMatrix[] wGateQ4Dev;
	private DeviceQ4KMatrix[] wUpQ4Dev;
	private DeviceQ4KMatrix[] wDownQ4Dev;
	private DeviceQ4KMatrix outputProjQ4Dev;

	/** Global transformer layers with GPU-resident weights (0 = CPU-only matmul). */
	private final int gpuLayersResolved;

	/** Non-null only when {@code --gpu-attention} is active on a CUDA backend. */
	private final CudaGqaAttention gqaGpu;
	/** How this handler's device KV mirrors store K and V ({@link DeviceKvFormats#select}); FP16 without GPU attention. */
	private final DeviceKvFormats deviceKvFormats;

	/**
	 * Reserved for the GPU-resident RMS-norm path. Currently always null: that path
	 * is deliberately not constructed (see the comment in the constructor and
	 * {@link CudaRmsNorm}).
	 */
	private final CudaRmsNorm rmsNormGpu;

	/**
	 * The device-resident decode region (norm, Q/K/V projection and RoPE, and with
	 * GPU attention the KV append, attention and, where the layer's other weights are
	 * on the device, the rest of the layer), non-null only with {@code --gpu-residency}
	 * on a CUDA backend whose Q/K/V projections are K-quant MMQ matrices on the
	 * device. Single-sequence decode only.
	 */
	private final ResidentQkvPath residentQkv;
	/** The decode batch device region over {@link #residentQkv}, or null (host-driven batch). */
	private final ResidentBatchDecode residentBatch;

	/**
	 * The prefill-window device region: a prefill window's norms, matmuls, SwiGLU,
	 * residual adds, RoPE and (with {@code --gpu-attention}) attention on the device,
	 * with the activations kept there between them. Non-null on a CUDA backend unless
	 * turned off ({@link PrefillWindowRegion#ENV_PROPERTY}); null after
	 * {@link #releaseGpuResources}.
	 */
	private PrefillWindowRegion prefillRegion;

	// ── KV cache adapter (optional — null = dev/stub mode, no eviction) ──────
	// When non-null, every completed forward pass flushes key/value data into
	// the KVCacheManager (GPU + CPU levels). Eviction under real memory pressure
	// is handled by the manager; local float[][] entries survive only as a
	// hot-path shortcut for the current request.
	private volatile NodeKVCacheAdapter kvAdapter;

	// ── Factory ───────────────────────────────────────────────────────────────

	/**
	 * Load weights from a GGUF file for the given shard range.
	 *
	 * @param modelPath path to the GGUF file (e.g.
	 *                  TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf)
	 * @param context   describes which layers/embeddings this node is responsible
	 *                  for
	 */
	public static LlamaTransformerHandler load(Path modelPath, ShardContext context) throws IOException {
		log.info("Loading GGUF shard: layers " + context.startLayer() + "–" + context.endLayer() + "  embd="
				+ context.hasEmbeddings() + "  outProj=" + context.hasOutputProjection() + "  file=" + modelPath);

		try (GgufReader r = GgufReader.open(modelPath)) {
			LlamaConfig cfg = LlamaConfig.from(r);
			log.info("Model: " + cfg);
			return new LlamaTransformerHandler(r, cfg, context, CpuMatVec.INSTANCE, ropePairingFor(cfg));
		}
	}

	/**
	 * Load weights and wire a specific {@link MatVec}.
	 *
	 * @param backend {@link CpuMatVec#INSTANCE} for CPU-only nodes,
	 *                {@code new CudaMatVecBackend(ctx)} for GPU nodes
	 */
	public static LlamaTransformerHandler load(Path modelPath, ShardContext context, MatVec backend)
			throws IOException {
		log.info("Loading GGUF shard: layers " + context.startLayer() + "–" + context.endLayer() + "  embd="
				+ context.hasEmbeddings() + "  outProj=" + context.hasOutputProjection() + "  backend="
				+ backend.getClass().getSimpleName() + "  file=" + modelPath);

		try (GgufReader r = GgufReader.open(modelPath)) {
			LlamaConfig cfg = LlamaConfig.from(r);
			log.info("Model: " + cfg);
			return new LlamaTransformerHandler(r, cfg, context, backend, ropePairingFor(cfg));
		}
	}

	/**
	 * Test-only: load with a forced RoPE pair layout, so a test can compare a
	 * file under both layouts. Production loads always use
	 * {@link #ropePairingFor(LlamaConfig)}; there is deliberately no flag or
	 * property that reaches this.
	 */
	static LlamaTransformerHandler load(Path modelPath, ShardContext context, MatVec backend,
			RopePairing ropePairing) throws IOException {
		try (GgufReader r = GgufReader.open(modelPath)) {
			LlamaConfig cfg = LlamaConfig.from(r);
			log.info("Model: " + cfg + "  ropePairing=" + ropePairing + " (forced)");
			return new LlamaTransformerHandler(r, cfg, context, backend, ropePairing);
		}
	}

	/**
	 * The RoPE pair layout for an architecture served by this handler. The LLaMA
	 * conversion permutes Q/K rows so adjacent pairs are right for {@code llama}
	 * and its derivatives; the Qwen2 conversion leaves them in the rotate-half
	 * layout, which a teacher-forced perplexity comparison on real files confirms
	 * (a wrong-layout run is two orders of magnitude worse).
	 */
	static RopePairing ropePairingFor(LlamaConfig cfg) {
		return switch (cfg.architecture()) {
		case "qwen2", "qwen2.5" -> RopePairing.SPLIT_HALF;
		default -> RopePairing.ADJACENT;
		};
	}

	/** Direct constructor used by {@link #newTestInstance} — no GGUF I/O. */
	@SuppressWarnings("java:S107") // many params intentional for test factory
	private LlamaTransformerHandler(
			LlamaConfig cfg, int startLayer, int endLayer,
			boolean hasEmbeddings, boolean hasOutputProj,
			float[] tokenEmbd, float[] outputNorm,
			GgufReader.QuantizedTensor outputProj,
			float[][] attnNorm, float[][] ffnNorm,
			GgufReader.QuantizedTensor[] wq,
			GgufReader.QuantizedTensor[] wk,
			GgufReader.QuantizedTensor[] wv,
			GgufReader.QuantizedTensor[] wo,
			GgufReader.QuantizedTensor[] wGate,
			GgufReader.QuantizedTensor[] wUp,
			GgufReader.QuantizedTensor[] wDown,
			float[][] bq, float[][] bk, float[][] bv,
			MatVec backend, SlidingWindow window) {
		this.cfg          = cfg;
		this.ropePairing  = ropePairingFor(cfg);
		this.backend      = backend;
		this.startLayer   = startLayer;
		this.endLayer     = endLayer;
		this.hasEmbeddings = hasEmbeddings;
		this.hasOutputProj = hasOutputProj;
		this.tokenEmbd    = tokenEmbd;
		this.outputNorm   = outputNorm;
		this.outputProj   = outputProj;
		this.attnNorm     = attnNorm;
		this.ffnNorm      = ffnNorm;
		this.wq           = wq;
		this.wk           = wk;
		this.wv           = wv;
		this.wo           = wo;
		this.wGate        = wGate;
		this.wUp          = wUp;
		this.wDown        = wDown;
		this.bq           = bq;
		this.bk           = bk;
		this.bv           = bv;
		this.layerWindows = window.forShard(startLayer, endLayer - startLayer);
		this.kvLayout = SessionKvLayout.fromEnv(cfg.kvDim());
		// Direct (test) constructor: no GPU upload — device matrices are unused.
		this.wqDev = this.wkDev = this.wvDev = this.woDev =
				this.wGateDev = this.wUpDev = this.wDownDev = null;
		this.outputProjDev = null;
		this.wqQ4Dev = this.wkQ4Dev = this.wvQ4Dev = this.woQ4Dev =
				this.wGateQ4Dev = this.wUpQ4Dev = this.wDownQ4Dev = null;
		this.outputProjQ4Dev = null;
		this.gpuLayersResolved = 0;
		this.gqaGpu = null;
		this.deviceKvFormats = DeviceKvFormats.F16;
		this.rmsNormGpu = null;
		this.residentQkv = null;
		this.residentBatch = null;
		this.prefillRegion = null;
		log.info(kvLayout.policySummary());
	}

	private LlamaTransformerHandler(GgufReader r, LlamaConfig cfg, ShardContext ctx, MatVec backend,
			RopePairing ropePairing) throws IOException {
		this.cfg = cfg;
		this.ropePairing = ropePairing;
		this.backend = backend;
		this.startLayer = ctx.startLayer();
		this.endLayer = ctx.endLayer();
		this.hasEmbeddings = ctx.hasEmbeddings();
		this.hasOutputProj = ctx.hasOutputProjection();
		this.kvLayout = SessionKvLayout.fromEnv(cfg.kvDim());
		log.info(kvLayout.policySummary());

		int L = endLayer - startLayer;
		this.layerWindows = SlidingWindow.forShard(r, ctx, log);

		// Embedding / output projection (conditional on shard position)
		this.tokenEmbd = hasEmbeddings ? r.tensor("token_embd.weight") : null;
		this.outputNorm = hasOutputProj ? r.tensor("output_norm.weight") : null;
		this.outputProj = hasOutputProj ? loadOutputProjection(r) : null;

		// Per-layer weights — norm weights are tiny F32 scalars; kept as float[].
		// Projection matrices (Q/K/V/O/Gate/Up/Down) are large quantised tensors;
		// loaded as raw bytes to avoid 6–8× dequantisation expansion at load time.
		attnNorm = new float[L][];
		ffnNorm = new float[L][];
		wq = new GgufReader.QuantizedTensor[L];
		wk = new GgufReader.QuantizedTensor[L];
		wv = new GgufReader.QuantizedTensor[L];
		wo = new GgufReader.QuantizedTensor[L];
		wGate = new GgufReader.QuantizedTensor[L];
		wUp = new GgufReader.QuantizedTensor[L];
		wDown = new GgufReader.QuantizedTensor[L];

		float[][] bqLocal = null;
		float[][] bkLocal = null;
		float[][] bvLocal = null;
		if (L > 0 && r.hasTensor("blk." + startLayer + ".attn_q.bias")) {
			bqLocal = new float[L][];
			bkLocal = new float[L][];
			bvLocal = new float[L][];
		}

		for (int li = 0; li < L; li++) {
			int i = li + startLayer;
			log.fine("Loading layer " + i + " weights...");
			attnNorm[li] = r.tensor("blk." + i + ".attn_norm.weight");
			ffnNorm[li] = r.tensor("blk." + i + ".ffn_norm.weight");
			wq[li] = r.tensorRaw("blk." + i + ".attn_q.weight");
			wk[li] = r.tensorRaw("blk." + i + ".attn_k.weight");
			wv[li] = r.tensorRaw("blk." + i + ".attn_v.weight");
			wo[li] = r.tensorRaw("blk." + i + ".attn_output.weight");
			wGate[li] = r.tensorRaw("blk." + i + ".ffn_gate.weight");
			wUp[li] = r.tensorRaw("blk." + i + ".ffn_up.weight");
			wDown[li] = r.tensorRaw("blk." + i + ".ffn_down.weight");
			if (bqLocal != null) {
				bqLocal[li] = r.tensor("blk." + i + ".attn_q.bias");
				bkLocal[li] = r.tensor("blk." + i + ".attn_k.bias");
				bvLocal[li] = r.tensor("blk." + i + ".attn_v.bias");
			}
		}

		this.bq = bqLocal;
		this.bk = bkLocal;
		this.bv = bvLocal;

		log.info("Shard loaded — " + L + " layers, " + (hasEmbeddings ? "with embeddings, " : "")
				+ (hasOutputProj ? "with output projection" : "no output projection")
				+ (bqLocal != null ? ", QKV biases (Qwen2-style)" : ""));

		// Upload dequantized weights to GPU when a GPU backend is provided.
		wqDev = wkDev = wvDev = woDev = wGateDev = wUpDev = wDownDev = null;
		outputProjDev = null;
		wqQ4Dev = wkQ4Dev = wvQ4Dev = woQ4Dev = wGateQ4Dev = wUpQ4Dev = wDownQ4Dev = null;
		outputProjQ4Dev = null;
		wqDevFp32 = wkDevFp32 = wvDevFp32 = woDevFp32 = wGateDevFp32 = wUpDevFp32 = wDownDevFp32 = null;
		outputProjDevFp32 = null;
		int resolvedLayers = 0;
		CudaGqaAttention gqa = null;
		CudaRmsNorm rmsNorm = null;
		// Chosen before the upload: its stop rule reserves the mirror at this size.
		this.deviceKvFormats = backend instanceof GpuMatVec && GpuAttentionOptions.fromEnv().preferGpuAttention()
				&& GqaAttentionKernel.isAvailable()
						? DeviceKvFormats.select(kvLayout.cacheTypes(), cfg.headDim(),
								() -> GqaAttentionKvKernel.tryLoad() != null)
						: DeviceKvFormats.F16;
		if (backend instanceof GpuMatVec cuda) {
			if (cuda.supportsHalfResident()) {
				resolvedLayers = uploadFp16Resident(cuda, L);
			} else {
				resolvedLayers = uploadFp32Resident(cuda, L);
			}
			if (GpuAttentionOptions.fromEnv().preferGpuAttention()) {
				gqa = CudaGqaAttention.tryCreate(cuda.gpuContext());
				if (gqa != null) {
					log.info("GPU-resident attention path active (gpu-attention="
							+ GpuAttentionOptions.fromEnv().policyLabel() + ")");
					DeviceKvTypeNotice.announce("Llama", kvLayout.cacheTypes(), deviceKvFormats, cfg.kvDim(),
							cfg.headDim());
				} else {
					log.warning("--gpu-attention requested on " + cuda.gpuContext().backendLabel()
							+ " backend — not yet implemented there, falling back to scalar CPU attention");
				}
			}
			// Deliberately not activated by default (unlike --gpu-attention above), despite
			// no dedicated CLI flag existing to opt out — see CudaRmsNorm's class javadoc
			// for why:
			// a live A/B on real TinyLlama decode showed this path's independent per-call
			// H2D-upload/kernel-launch/D2H-download round trip costs ~11x more than the
			// scalar CPU path it replaces (0.168ms vs 0.015ms decode p95), because nothing
			// yet keeps the activation device-resident across the surrounding GEMV calls
			// (which still do their own independent host round trip either side of this
			// one). Left unconstructed (null) until that residency gap is closed.
			rmsNorm = null;
		}
		this.gpuLayersResolved = resolvedLayers;
		this.gqaGpu = gqa;
		this.rmsNormGpu = rmsNorm;
		this.residentQkv = GpuResidencyOptions.fromEnv().requested() ? openResidentQkv(backend, L) : null;
		this.residentBatch = ResidentBatchDecode.open("Llama", this.residentQkv);
		this.prefillRegion = openPrefillRegion(backend, L, gqa != null);
	}

	/**
	 * Builds the prefill-window device region over every layer whose seven
	 * projections are on the device, or returns null (the host window path) when the
	 * backend is not CUDA, the region is turned off, or no layer qualifies. RoPE runs
	 * on the device in the model's own pairing, and attention moves into the region
	 * whenever the attention kernel is active.
	 */
	private PrefillWindowRegion openPrefillRegion(MatVec backend, int L, boolean attentionKernel) {
		if (!(backend instanceof CudaMatVec))
			return null;
		PrefillWindowRegion.Layer[] layers = new PrefillWindowRegion.Layer[L];
		for (int li = 0; li < L; li++) {
			layers[li] = PrefillWindowRegion.Layer.separate(
					PrefillWindowRegion.Matrix.of(wqQ4Dev, wqDev, li), PrefillWindowRegion.Matrix.of(wkQ4Dev, wkDev, li),
					PrefillWindowRegion.Matrix.of(wvQ4Dev, wvDev, li), PrefillWindowRegion.Matrix.of(woQ4Dev, woDev, li),
					PrefillWindowRegion.Matrix.of(wGateQ4Dev, wGateDev, li),
					PrefillWindowRegion.Matrix.of(wUpQ4Dev, wUpDev, li),
					PrefillWindowRegion.Matrix.of(wDownQ4Dev, wDownDev, li), attnNorm[li], ffnNorm[li],
					bq != null ? bq[li] : null, bk != null ? bk[li] : null, bv != null ? bv[li] : null);
		}
		PrefillWindowRegion region = PrefillWindowRegion.create("Llama", backend, prefillRegionShape(), layers,
				ropePairing, cfg.ropeTheta(), attentionKernel);
		return region == null ? null : region.withWindows(layerWindows);
	}

	private PrefillWindowRegion.Shape prefillRegionShape() {
		return new PrefillWindowRegion.Shape(cfg.hiddenDim(), cfg.numHeads() * cfg.headDim(), cfg.kvDim(),
				cfg.intermediateSize(), cfg.numHeads(), cfg.numKvHeads(), cfg.headDim(), cfg.gqaRatio(),
				cfg.rmsNormEps());
	}

	/** Whether prefill windows run through the prefill-window device region. */
	@Override
	public boolean prefillRegionActive() {
		return prefillRegion != null;
	}

	@Override
	public long prefillWindowDeviceBytes(int rows) {
		PrefillWindowRegion region = prefillRegion;
		return region == null ? 0L : region.windowDeviceBytes(rows);
	}

	/**
	 * Builds the device-resident decode region when this model and backend can run
	 * it, and otherwise says once why not and returns null (today's path).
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
		if (wqQ4Dev == null || wkQ4Dev == null || wvQ4Dev == null) {
			GpuResidencyOptions.announceUnsupported(log, "this model's Q/K/V projections",
					"are not K-quant MMQ matrices on the device (needs a K-quant file and --mmq on or auto)");
			return null;
		}
		// The file's own pair layout (split-half on Qwen2) and its Q/K/V biases, as the host path applies them.
		CudaRope rope = CudaRope.tryCreate(cuda.gpuContext(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
		ResidentQkvPath path;
		try {
			path = ResidentQkvPath.create(cuda.gpuContext(), cfg, attnNorm, wqQ4Dev, wkQ4Dev, wvQ4Dev,
					new ResidentLayerTail.Weights(ffnNorm, woQ4Dev, wGateQ4Dev, wUpQ4Dev, wDownQ4Dev), rope, null,
					bq != null ? new ResidentQkvPath.Biases(bq, bk, bv) : null);
		} catch (RuntimeException e) {
			GpuResidencyOptions.announceUnsupported(log, "the device-resident decode region",
					"could not be built (" + e.getMessage() + ")");
			return null;
		}
		return ResidentQkvPath.activate(log, path.withWindows(layerWindows), L, gqaGpu != null);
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

	/**
	 * Whether the decode region also runs the KV append and attention: the region is
	 * active, GPU attention is on, and the attention kernel runs this head width.
	 */
	boolean gpuResidencyAttentionActive() {
		return residentQkv != null && gqaGpu != null && residentQkv.attendsOnDevice();
	}

	/**
	 * Whether the decode region runs whole layers: it attends on the device, and at
	 * least one layer's output projection, FFN norm and FFN are on the device too.
	 */
	boolean gpuResidencyWholeLayerActive() {
		if (!gpuResidencyAttentionActive())
			return false;
		for (int li = 0; li < endLayer - startLayer; li++)
			if (residentQkv.runsWholeLayer(li))
				return true;
		return false;
	}

	/** Guards {@link #warnGpuAttentionFellBackOnce} so the hot path logs once. */
	private final java.util.concurrent.atomic.AtomicBoolean gpuAttentionFallbackWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	/** Guards {@link #warnKvMirrorGrowthFellBackOnce} so the hot path logs once. */
	private final java.util.concurrent.atomic.AtomicBoolean kvMirrorGrowthWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	/** Guards {@link #warnKvMirrorFellBackOnce} so the per-request path logs once. */
	private final java.util.concurrent.atomic.AtomicBoolean kvMirrorFallbackWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	/** Guards {@link #warnPrefillRegionFellBackOnce} so the hot path logs once. */
	private final java.util.concurrent.atomic.AtomicBoolean prefillRegionFallbackWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	/** Guards {@link #warnDeviceMatmulFellBackOnce} so the hot path logs once, not per matmul. */
	private final java.util.concurrent.atomic.AtomicBoolean deviceMatmulFallbackWarned =
			new java.util.concurrent.atomic.AtomicBoolean();

	/** Resolved global GPU layer count for JFR / diagnostics. */
	public int gpuLayersResolved() {
		return gpuLayersResolved;
	}

	/** Whether the GPU-resident attention path ({@code --gpu-attention}) is active for this handler. */
	@Override
	public boolean gpuAttentionActive() {
		return gqaGpu != null;
	}

	private int uploadFp16Resident(GpuMatVec cuda, int L) {
		boolean tryMmq = MmqOptions.fromEnv().preferMmq() && cuda.supportsQ4KMmq();
		if (tryMmq)
			log.info("Fused packed-weight MMQ enabled (mmq=" + MmqOptions.fromEnv().policyLabel() + ")");
		GpuLayerOffload policy = GpuLayerOffload.fromEnv();
		log.info("Uploading dequantized weights to GPU (FP16 device-resident"
				+ (tryMmq ? ", packed when the type has a fused kernel" : "")
				+ ", gpu-layers="
				+ policy.policyLabel(cfg.numLayers()) + ")…");
		int H  = cfg.hiddenDim();
		int KV = cfg.kvDim();
		int I  = cfg.intermediateSize();
		int V  = cfg.vocabSize();
		int totalLayers = cfg.numLayers();
		DeviceHalfMatrix[] wqD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] wkD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] wvD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] woD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] wGateD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] wUpD = new DeviceHalfMatrix[L];
		DeviceHalfMatrix[] wDownD = new DeviceHalfMatrix[L];
		DeviceQ4KMatrix[] wqQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] wkQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] wvQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] woQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] wGateQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] wUpQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceQ4KMatrix[] wDownQ4 = tryMmq ? new DeviceQ4KMatrix[L] : null;
		DeviceHalfMatrix outD = null;
		DeviceQ4KMatrix outQ4 = null;
		int resolvedGlobal = 0;
		try {
			long scratch = scratchReserveBytes(tryMmq);
			long layerBytes = 0L;
			int uploaded = 0;
			for (int li = 0; li < L; li++) {
				int global = startLayer + li;
				if (!policy.isAuto() && !policy.residentForGlobalLayer(global, totalLayers))
					continue;
				long freeBefore = cuda.gpuContext().freeVramBytes();
				long reserve = scratch + mirrorReserveBytes(uploaded + 1, L);
				if (policy.isAuto()
						&& !DeviceScratchBudget.canUploadAnotherLayer(freeBefore, layerBytes, reserve)) {
					log.info("Llama: stopping GPU upload at global layer " + global
							+ " to keep " + (reserve / (1024 * 1024)) + " MiB free for the forward pass"
							+ " — remainder on CPU");
					break;
				}
				try {
					uploadFp16Layer(cuda, li, H, KV, I, tryMmq,
							wqD, wkD, wvD, woD, wGateD, wUpD, wDownD,
							wqQ4, wkQ4, wvQ4, woQ4, wGateQ4, wUpQ4, wDownQ4);
					resolvedGlobal = Math.max(resolvedGlobal, global + 1);
					uploaded++;
					layerBytes = noteLayerUploadCost(cuda, freeBefore, layerBytes);
				} catch (IllegalStateException ex) {
					if (!handleLayerUploadOom(policy, ex, global, tryMmq ? "Q4K/FP16" : "FP16"))
						throw ex;
					break;
				}
			}
			boolean allLayersGpu = policy.isAuto()
					? resolvedGlobal >= totalLayers
					: policy.residentOutputProjection(totalLayers);
			if (outputProj != null && allLayersGpu) {
				try {
					if (Q4KResidentUpload.preferPacked(tryMmq, outputProj, H))
						outQ4 = cuda.uploadKQuant(outputProj.bytes(), V, H, outputProj.type());
					else
						outD = cuda.uploadHalf(dequantize(outputProj, V, H), V, H);
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					log.warning("Llama: OOM uploading output projection — using CPU matmul");
				}
			}
			assignFp16DeviceArrays(wqD, wkD, wvD, woD, wGateD, wUpD, wDownD, outD);
			assignQ4DeviceArrays(wqQ4, wkQ4, wvQ4, woQ4, wGateQ4, wUpQ4, wDownQ4, outQ4);
			if (policy.isAuto())
				policy = policy.withAutoResolved(resolvedGlobal);
			log.info("GPU weight upload complete (FP16"
					+ (tryMmq ? "+Q4K" : "")
					+ ", resolved gpu-layers="
					+ policy.resolvedCount(totalLayers) + ").");
			return policy.resolvedCount(totalLayers);
		} catch (IllegalStateException ex) {
			releaseFp16Upload(wqD, wkD, wvD, woD, wGateD, wUpD, wDownD, outD);
			releaseQ4Upload(wqQ4, wkQ4, wvQ4, woQ4, wGateQ4, wUpQ4, wDownQ4, outQ4);
			if (policy.mode() == GpuLayerOffload.Mode.ALL && GpuLayerOffload.isVramOom(ex)) {
				log.warning("Llama: insufficient GPU VRAM for full FP16-resident weights (" + ex.getMessage()
						+ "). Using CPU quantised matmul for projections.");
				return 0;
			}
			throw ex;
		}
	}

	private void uploadFp16Layer(GpuMatVec cuda, int li, int H, int KV, int I, boolean tryMmq,
			DeviceHalfMatrix[] wqD, DeviceHalfMatrix[] wkD, DeviceHalfMatrix[] wvD, DeviceHalfMatrix[] woD,
			DeviceHalfMatrix[] wGateD, DeviceHalfMatrix[] wUpD, DeviceHalfMatrix[] wDownD,
			DeviceQ4KMatrix[] wqQ4, DeviceQ4KMatrix[] wkQ4, DeviceQ4KMatrix[] wvQ4, DeviceQ4KMatrix[] woQ4,
			DeviceQ4KMatrix[] wGateQ4, DeviceQ4KMatrix[] wUpQ4, DeviceQ4KMatrix[] wDownQ4) {
		uploadProjection(cuda, wq[li], H, H, tryMmq, li, wqD, wqQ4);
		uploadProjection(cuda, wk[li], KV, H, tryMmq, li, wkD, wkQ4);
		uploadProjection(cuda, wv[li], KV, H, tryMmq, li, wvD, wvQ4);
		uploadProjection(cuda, wo[li], H, H, tryMmq, li, woD, woQ4);
		uploadProjection(cuda, wGate[li], I, H, tryMmq, li, wGateD, wGateQ4);
		uploadProjection(cuda, wUp[li], I, H, tryMmq, li, wUpD, wUpQ4);
		uploadProjection(cuda, wDown[li], H, I, tryMmq, li, wDownD, wDownQ4);
	}

	private static void uploadProjection(GpuMatVec cuda, GgufReader.QuantizedTensor quant,
			int rows, int cols, boolean tryMmq, int li,
			DeviceHalfMatrix[] halfSlot, DeviceQ4KMatrix[] q4Slot) {
		Q4KResidentUpload.uploadInto(cuda, quant, rows, cols, tryMmq, li, halfSlot, q4Slot);
	}

	private void assignFp16DeviceArrays(DeviceHalfMatrix[] wqD, DeviceHalfMatrix[] wkD, DeviceHalfMatrix[] wvD,
			DeviceHalfMatrix[] woD, DeviceHalfMatrix[] wGateD, DeviceHalfMatrix[] wUpD, DeviceHalfMatrix[] wDownD,
			DeviceHalfMatrix outD) {
		this.wqDev = wqD;
		this.wkDev = wkD;
		this.wvDev = wvD;
		this.woDev = woD;
		this.wGateDev = wGateD;
		this.wUpDev = wUpD;
		this.wDownDev = wDownD;
		this.outputProjDev = outD;
	}

	private void assignQ4DeviceArrays(DeviceQ4KMatrix[] wqQ4, DeviceQ4KMatrix[] wkQ4, DeviceQ4KMatrix[] wvQ4,
			DeviceQ4KMatrix[] woQ4, DeviceQ4KMatrix[] wGateQ4, DeviceQ4KMatrix[] wUpQ4, DeviceQ4KMatrix[] wDownQ4,
			DeviceQ4KMatrix outQ4) {
		this.wqQ4Dev = wqQ4;
		this.wkQ4Dev = wkQ4;
		this.wvQ4Dev = wvQ4;
		this.woQ4Dev = woQ4;
		this.wGateQ4Dev = wGateQ4;
		this.wUpQ4Dev = wUpQ4;
		this.wDownQ4Dev = wDownQ4;
		this.outputProjQ4Dev = outQ4;
	}

	private static void releaseFp16Upload(DeviceHalfMatrix[] wqD, DeviceHalfMatrix[] wkD, DeviceHalfMatrix[] wvD,
			DeviceHalfMatrix[] woD, DeviceHalfMatrix[] wGateD, DeviceHalfMatrix[] wUpD, DeviceHalfMatrix[] wDownD,
			DeviceHalfMatrix outD) {
		closeDeviceHalfMatrixArray(wqD);
		closeDeviceHalfMatrixArray(wkD);
		closeDeviceHalfMatrixArray(wvD);
		closeDeviceHalfMatrixArray(woD);
		closeDeviceHalfMatrixArray(wGateD);
		closeDeviceHalfMatrixArray(wUpD);
		closeDeviceHalfMatrixArray(wDownD);
		if (outD != null)
			outD.close();
	}

	private static void releaseQ4Upload(DeviceQ4KMatrix[] wqQ4, DeviceQ4KMatrix[] wkQ4, DeviceQ4KMatrix[] wvQ4,
			DeviceQ4KMatrix[] woQ4, DeviceQ4KMatrix[] wGateQ4, DeviceQ4KMatrix[] wUpQ4, DeviceQ4KMatrix[] wDownQ4,
			DeviceQ4KMatrix outQ4) {
		closeDeviceQ4KMatrixArray(wqQ4);
		closeDeviceQ4KMatrixArray(wkQ4);
		closeDeviceQ4KMatrixArray(wvQ4);
		closeDeviceQ4KMatrixArray(woQ4);
		closeDeviceQ4KMatrixArray(wGateQ4);
		closeDeviceQ4KMatrixArray(wUpQ4);
		closeDeviceQ4KMatrixArray(wDownQ4);
		if (outQ4 != null && !outQ4.isClosed())
			outQ4.close();
	}

	private int uploadFp32Resident(GpuMatVec cuda, int L) {
		GpuLayerOffload policy = GpuLayerOffload.fromEnv();
		log.info("Uploading dequantized weights to GPU (FP32 device-resident, gpu-layers="
				+ policy.policyLabel(cfg.numLayers()) + ")…");
		int H  = cfg.hiddenDim();
		int KV = cfg.kvDim();
		int I  = cfg.intermediateSize();
		int V  = cfg.vocabSize();
		int totalLayers = cfg.numLayers();
		DeviceFloatMatrix[] wqD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] wkD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] wvD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] woD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] wGateD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] wUpD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix[] wDownD = new DeviceFloatMatrix[L];
		DeviceFloatMatrix outD = null;
		int resolvedGlobal = 0;
		try {
			long scratch = scratchReserveBytes(false);
			long layerBytes = 0L;
			int uploaded = 0;
			for (int li = 0; li < L; li++) {
				int global = startLayer + li;
				if (!policy.isAuto() && !policy.residentForGlobalLayer(global, totalLayers))
					continue;
				long freeBefore = cuda.gpuContext().freeVramBytes();
				long reserve = scratch + mirrorReserveBytes(uploaded + 1, L);
				if (policy.isAuto()
						&& !DeviceScratchBudget.canUploadAnotherLayer(freeBefore, layerBytes, reserve)) {
					log.info("Llama: stopping GPU upload at global layer " + global
							+ " to keep " + (reserve / (1024 * 1024)) + " MiB free for the forward pass"
							+ " — remainder on CPU");
					break;
				}
				try {
					uploadFp32Layer(cuda, li, H, KV, I, wqD, wkD, wvD, woD, wGateD, wUpD, wDownD);
					resolvedGlobal = Math.max(resolvedGlobal, global + 1);
					uploaded++;
					layerBytes = noteLayerUploadCost(cuda, freeBefore, layerBytes);
				} catch (IllegalStateException ex) {
					if (!handleLayerUploadOom(policy, ex, global, "FP32"))
						throw ex;
					break;
				}
			}
			boolean allLayersGpu = policy.isAuto()
					? resolvedGlobal >= totalLayers
					: policy.residentOutputProjection(totalLayers);
			if (outputProj != null && allLayersGpu) {
				try {
					outD = cuda.upload(dequantize(outputProj, V, H), V, H);
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					log.warning("Llama: OOM uploading output projection — using CPU matmul");
				}
			}
			assignFp32DeviceArrays(wqD, wkD, wvD, woD, wGateD, wUpD, wDownD, outD);
			if (policy.isAuto())
				policy = policy.withAutoResolved(resolvedGlobal);
			log.info("GPU weight upload complete (FP32, resolved gpu-layers="
					+ policy.resolvedCount(totalLayers) + ").");
			return policy.resolvedCount(totalLayers);
		} catch (IllegalStateException ex) {
			releaseFp32Upload(wqD, wkD, wvD, woD, wGateD, wUpD, wDownD, outD);
			if (policy.mode() == GpuLayerOffload.Mode.ALL && GpuLayerOffload.isVramOom(ex)) {
				log.warning("Llama: insufficient GPU VRAM for full FP32-resident weights (" + ex.getMessage()
						+ "). Using CPU quantised matmul for projections.");
				return 0;
			}
			throw ex;
		}
	}

	private void uploadFp32Layer(GpuMatVec cuda, int li, int H, int KV, int I,
			DeviceFloatMatrix[] wqD, DeviceFloatMatrix[] wkD, DeviceFloatMatrix[] wvD, DeviceFloatMatrix[] woD,
			DeviceFloatMatrix[] wGateD, DeviceFloatMatrix[] wUpD, DeviceFloatMatrix[] wDownD) {
		wqD[li]    = cuda.upload(dequantize(wq[li],   H,  H), H,  H);
		wkD[li]    = cuda.upload(dequantize(wk[li],   KV, H), KV, H);
		wvD[li]    = cuda.upload(dequantize(wv[li],   KV, H), KV, H);
		woD[li]    = cuda.upload(dequantize(wo[li],   H,  H), H,  H);
		wGateD[li] = cuda.upload(dequantize(wGate[li], I, H), I,  H);
		wUpD[li]   = cuda.upload(dequantize(wUp[li],   I, H), I,  H);
		wDownD[li] = cuda.upload(dequantize(wDown[li], H, I), H,  I);
	}

	private void assignFp32DeviceArrays(DeviceFloatMatrix[] wqD, DeviceFloatMatrix[] wkD, DeviceFloatMatrix[] wvD,
			DeviceFloatMatrix[] woD, DeviceFloatMatrix[] wGateD, DeviceFloatMatrix[] wUpD, DeviceFloatMatrix[] wDownD,
			DeviceFloatMatrix outD) {
		this.wqDevFp32 = wqD;
		this.wkDevFp32 = wkD;
		this.wvDevFp32 = wvD;
		this.woDevFp32 = woD;
		this.wGateDevFp32 = wGateD;
		this.wUpDevFp32 = wUpD;
		this.wDownDevFp32 = wDownD;
		this.outputProjDevFp32 = outD;
	}

	private static void releaseFp32Upload(DeviceFloatMatrix[] wqD, DeviceFloatMatrix[] wkD, DeviceFloatMatrix[] wvD,
			DeviceFloatMatrix[] woD, DeviceFloatMatrix[] wGateD, DeviceFloatMatrix[] wUpD,
			DeviceFloatMatrix[] wDownD, DeviceFloatMatrix outD) {
		closeDeviceFloatMatrixArray(wqD);
		closeDeviceFloatMatrixArray(wkD);
		closeDeviceFloatMatrixArray(wvD);
		closeDeviceFloatMatrixArray(woD);
		closeDeviceFloatMatrixArray(wGateD);
		closeDeviceFloatMatrixArray(wUpD);
		closeDeviceFloatMatrixArray(wDownD);
		if (outD != null)
			outD.close();
	}

	/** @return true when upload should stop (OOM handled); false to rethrow */
	/**
	 * Logs the first device-matmul fallback only. This sits on the forward-pass hot
	 * path, and a card that is short of memory will hit it on every layer of every
	 * request, so logging each one would bury the process in identical lines.
	 */
	private void warnDeviceMatmulFellBackOnce(int li) {
		if (deviceMatmulFallbackWarned.compareAndSet(false, true))
			log.warning("Llama: out of device memory in a batched matmul at layer " + li
					+ " — using the CPU path for it. Lower --gpu-layers to keep more device memory free.");
	}

	/**
	 * Device bytes that must stay free once the weights are up, apart from the KV
	 * mirror: the narrowest prefill window and the dequant scratch when packed
	 * K-quant weights cannot be multiplied by the tiled kernel.
	 *
	 * <p>Both are allocated after the upload finishes, which is why a card filled to
	 * the brim with weights loads and decodes and then fails on a real prompt.
	 *
	 * @param packedKQuant whether K-quant weights are uploaded packed
	 */
	private long scratchReserveBytes(boolean packedKQuant) {
		long window = PrefillWindowFootprint.bytes(prefillRegionShape(), false,
				DeviceScratchBudget.RESERVED_WINDOW_ROWS);
		long dequant = packedKQuant && KQuantGemmKernel.tryLoad() == null
				? DeviceScratchBudget.dequantScratchBytes(cfg.hiddenDim(), cfg.kvDim(), cfg.intermediateSize())
				: 0L;
		return DeviceScratchBudget.reserveBytes(window, dequant);
	}

	/**
	 * Device bytes kept free for one request's GPU-attention KV mirror with
	 * {@code deviceLayers} of this shard's {@code layerCount} layers on the device
	 * ({@link DeviceScratchBudget#kvMirrorReserveBytes}); 0 under
	 * {@code --gpu-attention off}. The upload stop rule asks it with the layer about
	 * to be uploaded counted, so a weight layer is not uploaded into the memory a
	 * 512-token prompt's mirror grows into.
	 */
	private long mirrorReserveBytes(int deviceLayers, int layerCount) {
		if (!GpuAttentionOptions.fromEnv().preferGpuAttention())
			return 0L;
		return DeviceScratchBudget.kvMirrorReserveBytes(deviceLayers, layerCount - deviceLayers, cfg.kvDim(),
				deviceKvFormats);
	}

	@Override
	public long kvMirrorReserveDeviceBytes() {
		if (gqaGpu == null)
			return 0L;
		int L = endLayer - startLayer;
		int deviceLayers = 0;
		for (int li = 0; li < L; li++)
			if (layerGpuResident(li))
				deviceLayers++;
		return DeviceScratchBudget.kvMirrorReserveBytes(deviceLayers, L - deviceLayers, cfg.kvDim(), deviceKvFormats);
	}

	/**
	 * Stops an {@code auto} upload while the reserve is still intact, rather than
	 * when the allocator refuses. Filling the card loads and decodes perfectly
	 * well and then fails on the first prompt wider than a single token, so
	 * "it still fits" is the wrong place to stop.
	 *
	 * @return the layer cost in bytes, measured across the upload, or the previous
	 *         measurement when the free-memory query is unavailable
	 */
	private long noteLayerUploadCost(GpuMatVec cuda, long freeBefore, long knownLayerBytes) {
		long freeAfter = cuda.gpuContext().freeVramBytes();
		if (freeBefore <= 0 || freeAfter <= 0)
			return knownLayerBytes;
		return Math.max(knownLayerBytes, freeBefore - freeAfter);
	}

	private boolean handleLayerUploadOom(GpuLayerOffload policy, IllegalStateException ex, int globalLayer,
			String precision) {
		if (!GpuLayerOffload.isVramOom(ex))
			return false;
		if (policy.mode() == GpuLayerOffload.Mode.ALL)
			return false;
		log.warning("Llama: OOM at global layer " + globalLayer + " (" + precision
				+ ") — keeping earlier layers on GPU, remainder on CPU");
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

	private static void closeDeviceQ4KMatrixArray(DeviceQ4KMatrix[] a) {
		if (a == null)
			return;
		for (DeviceQ4KMatrix m : a) {
			if (m != null && !m.isClosed())
				m.close();
		}
	}

	@Override
	public void releaseGpuResources() {
		// The regions hold references to the device matrices below; close them first.
		if (residentBatch != null)
			residentBatch.close();
		if (residentQkv != null)
			residentQkv.close();
		if (prefillRegion != null)
			prefillRegion.close();
		prefillRegion = null;
		closeDeviceHalfMatrixArray(wqDev);
		closeDeviceHalfMatrixArray(wkDev);
		closeDeviceHalfMatrixArray(wvDev);
		closeDeviceHalfMatrixArray(woDev);
		closeDeviceHalfMatrixArray(wGateDev);
		closeDeviceHalfMatrixArray(wUpDev);
		closeDeviceHalfMatrixArray(wDownDev);
		wqDev = wkDev = wvDev = woDev = wGateDev = wUpDev = wDownDev = null;
		if (outputProjDev != null && !outputProjDev.isClosed())
			outputProjDev.close();
		outputProjDev = null;
		closeDeviceQ4KMatrixArray(wqQ4Dev);
		closeDeviceQ4KMatrixArray(wkQ4Dev);
		closeDeviceQ4KMatrixArray(wvQ4Dev);
		closeDeviceQ4KMatrixArray(woQ4Dev);
		closeDeviceQ4KMatrixArray(wGateQ4Dev);
		closeDeviceQ4KMatrixArray(wUpQ4Dev);
		closeDeviceQ4KMatrixArray(wDownQ4Dev);
		wqQ4Dev = wkQ4Dev = wvQ4Dev = woQ4Dev = wGateQ4Dev = wUpQ4Dev = wDownQ4Dev = null;
		if (outputProjQ4Dev != null && !outputProjQ4Dev.isClosed())
			outputProjQ4Dev.close();
		outputProjQ4Dev = null;
		closeDeviceFloatMatrixArray(wqDevFp32);
		closeDeviceFloatMatrixArray(wkDevFp32);
		closeDeviceFloatMatrixArray(wvDevFp32);
		closeDeviceFloatMatrixArray(woDevFp32);
		closeDeviceFloatMatrixArray(wGateDevFp32);
		closeDeviceFloatMatrixArray(wUpDevFp32);
		closeDeviceFloatMatrixArray(wDownDevFp32);
		wqDevFp32 = wkDevFp32 = wvDevFp32 = woDevFp32 = wGateDevFp32 = wUpDevFp32 = wDownDevFp32 = null;
		if (outputProjDevFp32 != null && !outputProjDevFp32.isClosed())
			outputProjDevFp32.close();
		outputProjDevFp32 = null;
		if (gqaGpu != null)
			gqaGpu.close();
	}

	private static void closeDeviceFloatMatrixArray(DeviceFloatMatrix[] a) {
		if (a == null) return;
		for (DeviceFloatMatrix m : a) {
			if (m != null && !m.isClosed())
				m.close();
		}
	}

	/**
	 * Loads the output projection weights, falling back to token_embd.weight when
	 * output.weight is absent (Llama 3.2 and other tied-embedding models set
	 * llama.tie_word_embeddings=true and omit the separate output weight tensor).
	 */
	private static GgufReader.QuantizedTensor loadOutputProjection(GgufReader r) throws IOException {
		if (r.hasTensor("output.weight")) {
			return r.tensorRaw("output.weight");
		}
		log.info(
				"output.weight not found — model uses tied embeddings; reusing token_embd.weight as output projection");
		return r.tensorRaw("token_embd.weight");
	}

	// ── KV adapter wiring ─────────────────────────────────────────────────────

	/**
	 * Wire the {@link NodeKVCacheAdapter} that bridges this handler's in-process
	 * {@code float[][]} KV arrays with the cluster-level {@link cab.ml.juno.kvcache.KVCacheManager}.
	 *
	 * <p>Call this immediately after construction (e.g. in
	 * {@link cab.ml.juno.player.EmbeddedNodeServer} after
	 * {@code loadShard()}). When {@code null} (the default), the handler operates
	 * in dev/stub mode: KV is kept only in the local concurrent map with no eviction.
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
	 * <em>and</em> from the {@link NodeKVCacheAdapter}'s GPU/CPU levels (if wired).
	 *
	 * <p>Call this when a request or session completes so VRAM and heap are freed.
	 * Safe to call even if no KV data was ever stored for this request.
	 *
	 * @param requestId the request or session identifier
	 */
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
		DeviceKvCache[] dev = kvCacheDev.remove(requestId);
		if (dev != null)
			for (DeviceKvCache d : dev)
				d.close();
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
		DeviceKvCache[] stale = kvCacheDev.remove(toId);
		if (stale != null)
			for (DeviceKvCache d : stale)
				d.close();
		HandlerKvShare.uploadMirrors("Llama", deviceLayersFor(toId, endLayer - startLayer), kvCacheK.get(toId),
				kvCacheV.get(toId), len, this::layerGpuResident);
		return true;
	}

	@Override
	public long saveKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		return HandlerKvSnapshot.save("Llama", kvCacheK, kvCacheV, requestId, stamp, file);
	}

	/**
	 * Host rows from the file through {@link HandlerKvSnapshot}; with GPU attention, copied into the request's device
	 * mirror on the layers that attend there, as a shared prefix is. The KV adapter's copy of the request, if any, is
	 * dropped: the next forward pass flushes every row to it again.
	 */
	@Override
	public long restoreKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		HandlerKvSnapshot.requireReproducible("Llama", kvLayout, gqaGpu != null ? deviceKvFormats : null);
		HandlerKvSnapshot.Restored r = HandlerKvSnapshot.read(kvLayout, endLayer - startLayer, requestId, stamp, file);
		HandlerKvSnapshot.install(kvCacheK, kvCacheV, requestId, r);
		DeviceKvCache[] stale = kvCacheDev.remove(requestId);
		if (stale != null)
			for (DeviceKvCache d : stale)
				d.close();
		HandlerKvShare.uploadMirrors("Llama", deviceLayersFor(requestId, endLayer - startLayer), r.k(), r.v(),
				stamp.positions(), this::layerGpuResident);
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
		return HandlerKvShare.supported(kvLayout, gqaGpu != null ? deviceKvFormats : null, kvAdapter);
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
		RopeShift rope = RopeShift.standard(cfg.headDim(), cfg.ropeTheta(), ropePairing);
		HandlerContextShift.shiftHost(kvCacheK, kvCacheV, requestId, seqLen, keep, discard, rope, cfg.numKvHeads());
		HandlerContextShift.shiftMirrors("Llama", kvCacheDev.get(requestId), kvCacheK.get(requestId),
				kvCacheV.get(requestId), seqLen, keep, discard, rope, cfg.numKvHeads());
		NodeKVCacheAdapter a = kvAdapter;
		if (a != null)
			a.evict(requestId);
	}

	/**
	 * Benchmarks only ({@link ContextShiftStepBench}): rebuilds the request's device
	 * KV mirrors from its host rows {@code [0, seqLen)}, as a shift does after moving
	 * them, so a cache filled directly on the host is read by device attention.
	 */
	void rewriteDeviceKv(String requestId, int seqLen) {
		HandlerContextShift.rewriteMirrors("Llama", kvCacheDev.get(requestId), kvCacheK.get(requestId),
				kvCacheV.get(requestId), seqLen);
	}

	/**
	 * Build a minimal {@link LlamaTransformerHandler} with random F32 weights for
	 * unit tests — bypasses GGUF loading entirely.
	 *
	 * <p>All projection matrices are stored as type-0 (F32) QuantizedTensors
	 * with random values so the forward pass exercises real math paths without
	 * requiring a model file.
	 *
	 * @param vocabSize    vocabulary size (output logit dimension)
	 * @param hiddenDim    residual stream dimension
	 * @param numHeads     number of query heads
	 * @param numKvHeads   number of key/value heads
	 * @param numLayers    total layers in the model (for config)
	 * @param startLayer   first layer this shard owns (inclusive)
	 * @param endLayer     last layer this shard owns (exclusive)
	 * @param hasEmbd      whether this shard should include the embedding lookup
	 * @param hasOutProj   whether this shard should include the output projection
	 * @param adapter      optional {@link NodeKVCacheAdapter}; pass {@code null} for
	 *                     dev/stub mode
	 */
	static LlamaTransformerHandler newTestInstance(
			int vocabSize, int hiddenDim, int numHeads, int numKvHeads,
			int numLayers, int startLayer, int endLayer,
			boolean hasEmbd, boolean hasOutProj,
			NodeKVCacheAdapter adapter) {
		return newTestInstance(vocabSize, hiddenDim, numHeads, numKvHeads, numLayers, startLayer, endLayer, hasEmbd,
				hasOutProj, adapter, 0.02f);
	}

	/**
	 * As above, with every weight drawn from {@code [-weightRange/2, weightRange/2)}.
	 * The default (0.02) keeps attention close to uniform; a test that must see
	 * how keys are positioned needs a wider range.
	 */
	static LlamaTransformerHandler newTestInstance(
			int vocabSize, int hiddenDim, int numHeads, int numKvHeads,
			int numLayers, int startLayer, int endLayer,
			boolean hasEmbd, boolean hasOutProj,
			NodeKVCacheAdapter adapter, float weightRange) {
		return newTestInstance(vocabSize, hiddenDim, numHeads, numKvHeads, numLayers, startLayer, endLayer, hasEmbd,
				hasOutProj, adapter, weightRange, SlidingWindow.NONE);
	}

	/** As above, under {@code window} (read at global layer indices, as a file's would be). */
	static LlamaTransformerHandler newTestInstance(
			int vocabSize, int hiddenDim, int numHeads, int numKvHeads,
			int numLayers, int startLayer, int endLayer,
			boolean hasEmbd, boolean hasOutProj,
			NodeKVCacheAdapter adapter, float weightRange, SlidingWindow window) {
		return newTestInstance(vocabSize, hiddenDim, numHeads, numKvHeads, numLayers, startLayer, endLayer, hasEmbd,
				hasOutProj, adapter, weightRange, window, 0);
	}

	/**
	 * As above, with every layer's projection weights re-encoded as GGUF tensor type {@code weightType} (0 keeps
	 * F32); the embedding and output projection stay F32. Lets a test run the CPU integer kernels on random weights.
	 */
	static LlamaTransformerHandler newTestInstance(
			int vocabSize, int hiddenDim, int numHeads, int numKvHeads,
			int numLayers, int startLayer, int endLayer,
			boolean hasEmbd, boolean hasOutProj,
			NodeKVCacheAdapter adapter, float weightRange, SlidingWindow window, int weightType) {

		LlamaConfig cfg = LlamaConfig.synthetic(
				vocabSize, hiddenDim, numHeads, numKvHeads, numLayers);

		int L = endLayer - startLayer;
		int H = hiddenDim;
		int kvDim = (hiddenDim / numHeads) * numKvHeads;
		int I = hiddenDim * 4; // typical intermediateSize ≈ 4×hiddenDim (rough)

		java.util.Random rng = new java.util.Random(42);

		// Embedding / output weights
		float[] tokenEmbd   = hasEmbd     ? randF32(vocabSize * H, rng, weightRange) : null;
		float[] outputNorm  = hasOutProj  ? randF32(H, rng, weightRange)             : null;
		GgufReader.QuantizedTensor outputProj =
				hasOutProj ? f32Tensor("output.weight", vocabSize, H, rng, weightRange) : null;

		// Per-layer weights
		float[][] attnNorm = new float[L][];
		float[][] ffnNorm  = new float[L][];
		GgufReader.QuantizedTensor[] wq     = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wk     = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wv     = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wo     = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wGate  = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wUp    = new GgufReader.QuantizedTensor[L];
		GgufReader.QuantizedTensor[] wDown  = new GgufReader.QuantizedTensor[L];

		for (int li = 0; li < L; li++) {
			attnNorm[li] = randF32(H, rng, weightRange);
			ffnNorm[li]  = randF32(H, rng, weightRange);
			wq[li]   = asType(f32Tensor("wq."   + li, H,     H,    rng, weightRange), weightType);
			wk[li]   = asType(f32Tensor("wk."   + li, kvDim, H,    rng, weightRange), weightType);
			wv[li]   = asType(f32Tensor("wv."   + li, kvDim, H,    rng, weightRange), weightType);
			wo[li]   = asType(f32Tensor("wo."   + li, H,     H,    rng, weightRange), weightType);
			wGate[li]= asType(f32Tensor("wGate."+ li, I,     H,    rng, weightRange), weightType);
			wUp[li]  = asType(f32Tensor("wUp."  + li, I,     H,    rng, weightRange), weightType);
			wDown[li]= asType(f32Tensor("wDown."+ li, H,     I,    rng, weightRange), weightType);
		}

		LlamaTransformerHandler h = new LlamaTransformerHandler(
				cfg, startLayer, endLayer, hasEmbd, hasOutProj,
				tokenEmbd, outputNorm, outputProj,
				attnNorm, ffnNorm, wq, wk, wv, wo, wGate, wUp, wDown,
				null, null, null,
				CpuMatVec.INSTANCE, window);
		h.kvAdapter = adapter;
		return h;
	}

	/** Package-private for testing: each local layer's attention window, 0 for none. */
	int[] attentionWindows() {
		return layerWindows.clone();
	}

	/** Random F32 float array. */
	private static float[] randF32(int n, java.util.Random rng, float range) {
		float[] a = new float[n];
		for (int i = 0; i < n; i++) a[i] = (rng.nextFloat() - 0.5f) * range;
		return a;
	}

	/** An F32 tensor re-encoded as GGUF tensor type {@code type}; 0 returns it unchanged. */
	private static GgufReader.QuantizedTensor asType(GgufReader.QuantizedTensor f32, int type) {
		if (type == 0)
			return f32;
		float[] v = new float[(int) f32.nelems()];
		f32.data().asByteBuffer().order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(v);
		return new GgufReader.QuantizedTensor(f32.name(), type, f32.nelems(), LoraMerge.requantize(v, type, 0, 0));
	}

	/** Create a type-0 (F32) QuantizedTensor with random values, shape rows×cols. */
	private static GgufReader.QuantizedTensor f32Tensor(String name, int rows, int cols,
			java.util.Random rng, float range) {
		int n = rows * cols;
		java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocate(n * 4)
				.order(java.nio.ByteOrder.LITTLE_ENDIAN);
		for (int i = 0; i < n; i++)
			bb.putFloat((rng.nextFloat() - 0.5f) * range);
		return new GgufReader.QuantizedTensor(name, 0, n, bb.array());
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

		evt.handlerType = "llama";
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
		return Optional.of(rmsNorm(x, outputNorm, cfg.rmsNormEps()));
	}

	@Override
	public boolean isReady() {
		return true;
	}

	/**
	 * Batched prefill forward pass: processes a window of new prompt tokens in one
	 * call, issuing one GEMM per weight matrix per layer instead of one GEMV per
	 * token per weight matrix. Attention remains per-token (causal mask, growing KV
	 * cache) — only the ~7 linear projections per layer are batched.
	 *
	 * <p>For intermediate nodes the result carries all window activations flattened
	 * as {@code float[windowSize * hiddenDim]}. For the final node only the
	 * last-position logits are returned.
	 */
	/**
	 * See {@link ForwardPassHandler#embedToken(int)}. Throws if this shard
	 * doesn't own the embedding table — mirrors the existing hasEmbeddings
	 * guard used by {@link #forwardBatch} and {@link #getInitialActivation}.
	 */
	@Override
	public float[] embedToken(int tokenId) {
		if (!hasEmbeddings) {
			throw new UnsupportedOperationException(
					"embedToken() called on a shard with hasEmbeddings=false (this node does not own the embedding table)");
		}
		int H = cfg.hiddenDim();
		int clamped = Math.max(0, Math.min(tokenId, cfg.vocabSize() - 1));
		float[] x = new float[H];
		System.arraycopy(tokenEmbd, clamped * H, x, 0, H);
		return x;
	}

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
		boolean usingActivations = !(hasEmbeddings && request.isFirstNode());
		log.info("[prefill] forwardBatch ENTER requestId=" + request.requestId() + " W=" + W
				+ " startPos=" + request.startPosition() + " hasEmbeddings=" + hasEmbeddings
				+ " isFirstNode=" + request.isFirstNode() + " usingActivations=" + usingActivations
				+ " hasOutputProj=" + hasOutputProj);

		WindowStepEvent embedEvt = WindowStepEvent.start();
		float[][] x;
		// See getInitialActivation() for why this checks request.isFirstNode()
		// rather than relying on hasEmbeddings alone: node 0 may still receive
		// an activations-based window (vision patches spliced in by
		// VisionAwareForwardPassHandler) instead of raw token IDs.
		if (hasEmbeddings && request.isFirstNode()) {
			// Embedding lookup for each token in the window
			x = new float[W][H];
			for (int b = 0; b < W; b++) {
				int tokenId = request.tokenIds()[b];
				tokenId = Math.max(0, Math.min(tokenId, cfg.vocabSize() - 1));
				System.arraycopy(tokenEmbd, tokenId * H, x[b], 0, H);
			}
		} else {
			// Unflatten incoming activations: float[windowSize * H] → float[W][H]
			x = new float[W][H];
			float[] flat = request.activations();
			for (int b = 0; b < W; b++) {
				System.arraycopy(flat, b * H, x[b], 0, H);
			}
		}
		embedEvt.end(WindowStepEvent.EMBED, W, request.startPosition());

		x = runLayersBatch(x, request.requestId(), request.startPosition());

		if (hasOutputProj) {
			// Only the last position's logits are needed after prefill
			long projStart = System.nanoTime();
			WindowStepEvent headEvt = WindowStepEvent.start();
			float[] lastX = x[W - 1];
			float[] logits = outputProjection(lastX);
			headEvt.end(WindowStepEvent.LM_HEAD, W, request.startPosition());
			log.info("[prefill] forwardBatch EXIT (final node) requestId=" + request.requestId() + " outputProjMs="
					+ ms(projStart, System.nanoTime()) + " totalMs=" + ms(start, System.nanoTime()));
			return new BatchForwardResult(request.requestId(), null, logits, W, System.nanoTime() - start);
		}

		// Flatten activations back to float[W * H] for the next node
		float[] flat = new float[W * H];
		for (int b = 0; b < W; b++) System.arraycopy(x[b], 0, flat, b * H, H);
		log.info("[prefill] forwardBatch EXIT (intermediate node) requestId=" + request.requestId() + " totalMs="
				+ ms(start, System.nanoTime()));
		return new BatchForwardResult(request.requestId(), flat, null, W, System.nanoTime() - start);
	}

	/**
	 * Speculative-decode verify: same windowed one-GEMM-per-layer path as
	 * {@link #forwardBatch}, but every position's logits are kept instead of only
	 * the last — {@link #outputProjectionBatch} already computes one LM-head GEMM
	 * over all window positions, so no new low-level plumbing is needed here, only
	 * returning what it already produces instead of discarding all but the last row.
	 */
	@Override
	public VerifyBatchResult forwardVerify(BatchForwardRequest request, ShardContext context) {
		String id = request.requestId();
		inFlight.enter(id);
		try {
			return forwardVerifyUnguarded(request, context);
		} finally {
			inFlight.exit(id);
		}
	}

	private VerifyBatchResult forwardVerifyUnguarded(BatchForwardRequest request, ShardContext context) {
		long start = System.nanoTime();
		int W = request.windowSize();
		int H = cfg.hiddenDim();

		float[][] x;
		if (hasEmbeddings && request.isFirstNode()) {
			x = new float[W][H];
			for (int b = 0; b < W; b++) {
				int tokenId = request.tokenIds()[b];
				tokenId = Math.max(0, Math.min(tokenId, cfg.vocabSize() - 1));
				System.arraycopy(tokenEmbd, tokenId * H, x[b], 0, H);
			}
		} else {
			x = new float[W][H];
			float[] flatIn = request.activations();
			for (int b = 0; b < W; b++) {
				System.arraycopy(flatIn, b * H, x[b], 0, H);
			}
		}

		x = runLayersBatch(x, request.requestId(), request.startPosition());

		if (hasOutputProj) {
			float[][] logitsPerPos = outputProjectionBatch(x);
			int vocabSize = logitsPerPos[0].length;
			float[] flatLogits = new float[W * vocabSize];
			for (int b = 0; b < W; b++) {
				System.arraycopy(logitsPerPos[b], 0, flatLogits, b * vocabSize, vocabSize);
			}
			return new VerifyBatchResult(request.requestId(), null, flatLogits, W, System.nanoTime() - start);
		}

		float[] flatOut = new float[W * H];
		for (int b = 0; b < W; b++) System.arraycopy(x[b], 0, flatOut, b * H, H);
		return new VerifyBatchResult(request.requestId(), flatOut, null, W, System.nanoTime() - start);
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
			for (int b = 0; b < N; b++) {
				int tokenId = Math.max(0, Math.min(request.tokenIds()[b], cfg.vocabSize() - 1));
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
			float[][] logits = outputProjectionDecode(x);
			return new MultiDecodeForwardResult(logits, null, N, System.nanoTime() - start);
		}

		float[] flat = new float[N * H];
		for (int b = 0; b < N; b++)
			System.arraycopy(x[b], 0, flat, b * H, H);
		return new MultiDecodeForwardResult(null, flat, N, System.nanoTime() - start);
	}

	/**
	 * Run all assigned transformer layers for N independent decode streams in one
	 * batched matmul pass per weight matrix.
	 */
	private float[][] runLayersMultiDecode(float[][] x, java.util.List<String> requestIds, int[] positions) {
		int N = x.length;
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();

		SessionKvTensor[][] kCaches = new SessionKvTensor[N][];
		SessionKvTensor[][] vCaches = new SessionKvTensor[N][];
		DeviceKvCache[][] devCaches = new DeviceKvCache[N][];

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
			devCaches[i] = deviceLayersFor(requestId, L);
		}

		BatchWorkspace ws = new BatchWorkspace(N, cfg.hiddenDim(), cfg.intermediateSize(),
				kvDim);

		ResidentBatchDecode.Step step = residentBatch != null ? residentBatch.open(N) : null;
		try {
			for (int li = 0; li < L; li++) {
				SessionKvTensor[] kLayers = new SessionKvTensor[N];
				SessionKvTensor[] vLayers = new SessionKvTensor[N];
				DeviceKvCache[] devLayers = new DeviceKvCache[N];
				boolean resident = layerGpuResident(li);
				for (int i = 0; i < N; i++) {
					kLayers[i] = kCaches[i][li];
					vLayers[i] = vCaches[i][li];
					devLayers[i] = (devCaches[i] != null && resident) ? devCaches[i][li] : null;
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

	/**
	 * Single transformer layer over N independent decode streams. Linear
	 * projections are batched; attention runs per stream with its own KV cache
	 * and position.
	 *
	 * <p>The per-op JFR events emitted here (RmsNorm/Rope/ResidualAdd/SwiGlu)
	 * record {@code positions[0]} as their start position — streams in a
	 * {@code --parallel} batch may sit at different KV positions, so this is a
	 * representative value for prefill/decode bucketing, not an exact one for
	 * every row in the call.
	 */
	private float[][] transformerLayerMultiDecode(float[][] x, int li, int[] positions,
			SessionKvTensor[] kCacheLayers, SessionKvTensor[] vCacheLayers, BatchWorkspace ws,
			DeviceKvCache[] deviceKvLayers) {
		int N = x.length;
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		int kvDim = cfg.kvDim();

		RmsNormEvent normEvt1 = new RmsNormEvent();
		normEvt1.begin();
		rmsNormIntoGpuOrCpu(x, attnNorm[li], cfg.rmsNormEps(), ws.norm1);
		normEvt1.windowSize = N;
		normEvt1.startPosition = positions[0];
		normEvt1.dimension = H;
		normEvt1.commit();

		decodeBatchLayerInto(wq[li], wqDev, wqDevFp32, wqQ4Dev, li, ws.norm1, ws.q, H, H);
		decodeBatchLayerInto(wk[li], wkDev, wkDevFp32, wkQ4Dev, li, ws.norm1, ws.k, kvDim, H);
		decodeBatchLayerInto(wv[li], wvDev, wvDevFp32, wvQ4Dev, li, ws.norm1, ws.v, kvDim, H);

		if (bq != null) {
			for (int b = 0; b < N; b++) {
				addInPlace(ws.q[b], bq[li]);
				addInPlace(ws.k[b], bk[li]);
				addInPlace(ws.v[b], bv[li]);
			}
		}

		RopeEvent ropeEvt = new RopeEvent();
		ropeEvt.begin();
		for (int b = 0; b < N; b++) {
			int pos = positions[b];
			rope(ws.q[b], pos, cfg.numHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
			rope(ws.k[b], pos, cfg.numKvHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
		}
		ropeEvt.windowSize = N;
		ropeEvt.startPosition = positions[0];
		ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
		ropeEvt.commit();

		for (int b = 0; b < N; b++) {
			int pos = positions[b];
			kCacheLayers[b].writeToken(pos, ws.k[b]);
			vCacheLayers[b].writeToken(pos, ws.v[b]);
			if (deviceKvLayers != null && deviceKvLayers[b] != null && deviceKvLayers[b].live()) {
				try {
					deviceKvLayers[b].appendToken(pos, ws.k[b], ws.v[b], N);
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					warnKvMirrorGrowthFellBackOnce();
					deviceKvLayers[b].close();
				}
			}
		}

		// A mirror is only usable when it holds every position the kernel will read.
		// Device memory is never zeroed, so a mirror that is short of the host
		// tensors -- retired mid-request, or created for a request whose prefix was
		// restored into the host tensors only -- would otherwise be read as history.
		boolean allDeviceResident = false;
		if (deviceKvLayers != null) {
			allDeviceResident = true;
			for (int b = 0; b < N; b++) {
				if (deviceKvLayers[b] == null || !deviceKvLayers[b].readableThrough(positions[b] + 1)) {
					allDeviceResident = false;
					break;
				}
			}
		}
		boolean gpuAttnDispatched = false;
		if (allDeviceResident) {
			int[] seqLens = new int[N];
			for (int b = 0; b < N; b++)
				seqLens[b] = positions[b] + 1;
			// Guarded at the dispatch boundary rather than at each allocation inside:
			// the kernel allocates scratch of its own, and any of it can fail on a
			// card this full. Whatever fails, the answer is the same -- run this
			// layer's attention from the CPU tensors, which hold the same history.
			try {
				gpuAttnDispatched = gqaGpu.attendBatched(deviceKvLayers, ws.q, seqLens, ws.attnOut,
						cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
			} catch (IllegalStateException ex) {
				if (!GpuLayerOffload.isVramOom(ex))
					throw ex;
				// The kernel takes every request in the batch at once, so which mirror
				// it ran out of memory on is not recoverable here. Retire all of them
				// for this layer: over-retiring costs throughput, under-retiring would
				// leave one being read past its written prefix.
				warnGpuAttentionFellBackOnce();
				retireMirrors(deviceKvLayers);
				gpuAttnDispatched = false;
			}
		}
		if (!gpuAttnDispatched) {
			for (int b = 0; b < N; b++) {
				int seqLen = positions[b] + 1;
				KvRows kView = kCacheLayers[b].attentionRows(seqLen);
				KvRows vView = vCacheLayers[b].attentionRows(seqLen);
				decodeBatchAttend(ws.q[b], kView, vView, seqLen, ws.attnOut[b], layerWindows[li]);
			}
		}

		decodeBatchLayerInto(wo[li], woDev, woDevFp32, woQ4Dev, li, ws.attnOut, ws.attnProj, H, H);

		ResidualAddEvent residEvt1 = new ResidualAddEvent();
		residEvt1.begin();
		for (int b = 0; b < N; b++)
			for (int d = 0; d < H; d++)
				x[b][d] += ws.attnProj[b][d];
		residEvt1.windowSize = N;
		residEvt1.startPosition = positions[0];
		residEvt1.dimension = H;
		residEvt1.commit();

		RmsNormEvent normEvt2 = new RmsNormEvent();
		normEvt2.begin();
		rmsNormIntoGpuOrCpu(x, ffnNorm[li], cfg.rmsNormEps(), ws.norm2);
		normEvt2.windowSize = N;
		normEvt2.startPosition = positions[0];
		normEvt2.dimension = H;
		normEvt2.commit();

		decodeBatchLayerInto(wGate[li], wGateDev, wGateDevFp32, wGateQ4Dev, li, ws.norm2, ws.gate, I, H);
		decodeBatchLayerInto(wUp[li], wUpDev, wUpDevFp32, wUpQ4Dev, li, ws.norm2, ws.up, I, H);

		SwiGluEvent swigluEvt = new SwiGluEvent();
		swigluEvt.begin();
		for (int b = 0; b < N; b++)
			for (int i = 0; i < I; i++)
				ws.hidden[b][i] = silu(ws.gate[b][i]) * ws.up[b][i];
		swigluEvt.windowSize = N;
		swigluEvt.startPosition = positions[0];
		swigluEvt.dimension = I;
		swigluEvt.commit();

		decodeBatchLayerInto(wDown[li], wDownDev, wDownDevFp32, wDownQ4Dev, li, ws.hidden, ws.ffnOut, H, I);

		ResidualAddEvent residEvt2 = new ResidualAddEvent();
		residEvt2.begin();
		for (int b = 0; b < N; b++)
			for (int d = 0; d < H; d++)
				x[b][d] += ws.ffnOut[b][d];
		residEvt2.windowSize = N;
		residEvt2.startPosition = positions[0];
		residEvt2.dimension = H;
		residEvt2.commit();

		return x;
	}

	/**
	 * Run all assigned transformer layers in batch mode, processing {@code W}
	 * positions in one pass. KV cache is grown to accommodate
	 * {@code startPos + W - 1} before any write.
	 */
	private float[][] runLayersBatch(float[][] x, String requestId, int startPos) {
		int W = x.length;
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();
		int lastPos = startPos + W - 1;

		boolean isNew = !kvCacheK.containsKey(requestId) && kvCacheK.putIfAbsent(requestId, newKLayers(requestId, L)) == null;
		kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));

		SessionKvTensor[] kCache = kvCacheK.get(requestId);
		SessionKvTensor[] vCache = kvCacheV.get(requestId);
		DeviceKvCache[] devCache = deviceLayersFor(requestId, L);

		NodeKVCacheAdapter a = kvAdapter;
		if (isNew && startPos > 0 && a != null) {
			for (int li = 0; li < L; li++) {
				int absLayer = startLayer + li;
				final int i = li;
				a.tryRestore(requestId, absLayer, kvDim).ifPresent(pair -> restoreLayer(kCache[i], vCache[i], pair, kvDim));
			}
		}

		for (int li = 0; li < L; li++) {
			kCache[li].ensureCapacity(lastPos);
			vCache[li].ensureCapacity(lastPos);
		}

		BatchWorkspace ws = new BatchWorkspace(W, cfg.hiddenDim(), cfg.intermediateSize(),
				kvDim);

		log.info("[prefill] runLayersBatch START requestId=" + requestId + " W=" + W + " L=" + L
				+ " startPos=" + startPos + " lastPos=" + lastPos + " kvDim=" + kvDim);
		long layersStart = System.nanoTime();
		PrefillWindowRegion.Window win = openPrefillWindow(W);
		try {
			for (int li = 0; li < L; li++) {
				long layerStart = System.nanoTime();
				DeviceKvCache dev = (devCache != null && layerGpuResident(li) && devCache[li].live())
						? devCache[li]
						: null;
				x = transformerLayerBatch(x, li, startPos, kCache[li], vCache[li], ws, dev, win);
				double layerMs = (System.nanoTime() - layerStart) / 1_000_000.0;
				log.info("[prefill] layer " + (li + 1) + "/" + L + " done in " + String.format("%.1f", layerMs)
						+ "ms  requestId=" + requestId);
			}
			if (win != null)
				materializeResidual(win, x, startPos);
		} finally {
			if (win != null)
				win.close();
		}
		log.info("[prefill] runLayersBatch DONE requestId=" + requestId + " totalMs="
				+ String.format("%.1f", (System.nanoTime() - layersStart) / 1_000_000.0));

		if (a != null) {
			int seqLen = lastPos + 1;
			for (int li = 0; li < L; li++) {
				a.flush(requestId, startLayer + li, kCache[li], vCache[li], seqLen);
			}
		}

		return x;
	}


	/**
	 * Pre-allocated scratch buffers for one batched-prefill call, reused across
	 * all L transformer layers. Allocating once here instead of per-layer reduces
	 * per-prefill temporary allocation from ~167 MB (22 layers × 7.6 MB/layer) to
	 * ~5 MB (one workspace), eliminating the GC pressure that was inflating
	 * decode-phase p95 latency.
	 */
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
	}

	/**
	 * Single transformer layer executed over a batch of {@code W} positions using
	 * pre-allocated workspace buffers. All intermediate results write into
	 * {@code ws}; residual connections are in-place on {@code x}. Zero heap
	 * allocation on the CPU Q4_K / Q8_0 path.
	 */
	private float[][] transformerLayerBatch(float[][] x, int li, int startPos,
			SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer, BatchWorkspace ws, DeviceKvCache deviceKv,
			PrefillWindowRegion.Window win) {
		if (win != null && prefillRegion != null && prefillRegion.eligible(li))
			return transformerLayerOnDevice(x, li, startPos, kCacheLayer, vCacheLayer, ws, deviceKv, win);
		if (win != null)
			materializeResidual(win, x, startPos); // this layer reads the residual on the host
		int W    = x.length;
		int H    = cfg.hiddenDim();
		int I    = cfg.intermediateSize();
		int kvDim = cfg.kvDim();

		long t0 = System.nanoTime();

		RmsNormEvent normEvt1 = new RmsNormEvent();
		normEvt1.begin();
		rmsNormIntoGpuOrCpu(x, attnNorm[li], cfg.rmsNormEps(), ws.norm1);
		normEvt1.windowSize = W;
		normEvt1.startPosition = startPos;
		normEvt1.dimension = H;
		normEvt1.commit();

		projectWindow(wq[li], wqDev, wqDevFp32, wqQ4Dev, li, ws.norm1, ws.q,    H,     H, startPos);
		projectWindow(wk[li], wkDev, wkDevFp32, wkQ4Dev, li, ws.norm1, ws.k,    kvDim, H, startPos);
		projectWindow(wv[li], wvDev, wvDevFp32, wvQ4Dev, li, ws.norm1, ws.v,    kvDim, H, startPos);

		if (bq != null) {
			WindowStepEvent biasEvt = WindowStepEvent.start();
			for (int b = 0; b < W; b++) {
				addInPlace(ws.q[b], bq[li]);
				addInPlace(ws.k[b], bk[li]);
				addInPlace(ws.v[b], bv[li]);
			}
			biasEvt.end(WindowStepEvent.BIAS_ADD, W, startPos);
		}

		long t1 = System.nanoTime(); // qkv projection done

		RopeEvent ropeEvt = new RopeEvent();
		ropeEvt.begin();
		for (int b = 0; b < W; b++) {
			rope(ws.q[b], startPos + b, cfg.numHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
			rope(ws.k[b], startPos + b, cfg.numKvHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
		}
		ropeEvt.windowSize = W;
		ropeEvt.startPosition = startPos;
		ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
		ropeEvt.commit();

		WindowStepEvent kvEvt = WindowStepEvent.start();
		// The CPU tensors are written first and unconditionally: the device cache
		// is a mirror of them, never the only copy. That is what makes dropping
		// the mirror safe at any point -- no KV history is lost with it.
		for (int b = 0; b < W; b++) {
			kCacheLayer.writeToken(startPos + b, ws.k[b]);
			vCacheLayer.writeToken(startPos + b, ws.v[b]);
		}
		if (deviceKv != null)
			deviceKv = appendKvWindow(deviceKv, startPos, ws.k, ws.v, W);
		kvEvt.end(WindowStepEvent.KV_WRITE, W, startPos);

		long t2 = System.nanoTime(); // rope + cache write done

		AttentionEvent attnEvt = new AttentionEvent();
		attnEvt.begin();
		boolean gpuAttnDispatched = false;
		// readableThrough covers the widest position the kernel will read in this
		// window; see the note in the multi-request path above.
		if (deviceKv != null && deviceKv.readableThrough(startPos + W)) {
			int[] seqLens = new int[W];
			DeviceKvCache[] kvPerB = new DeviceKvCache[W];
			for (int b = 0; b < W; b++) {
				seqLens[b] = startPos + b + 1;
				kvPerB[b] = deviceKv;
			}
			// Guarded at the dispatch boundary rather than at each allocation inside:
			// the kernel allocates scratch of its own, and any of it can fail on a
			// card this full. Whatever fails, the answer is the same -- run this
			// layer's attention from the CPU tensors, which hold the same history.
			try {
				gpuAttnDispatched = gqaGpu.attendBatched(kvPerB, ws.q, seqLens, ws.attnOut,
						cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
			} catch (IllegalStateException ex) {
				if (!GpuLayerOffload.isVramOom(ex))
					throw ex;
				warnGpuAttentionFellBackOnce();
				deviceKv.close();
				gpuAttnDispatched = false;
			}
		}
		if (!gpuAttnDispatched) {
			KvRows kView = kCacheLayer.attentionRows(startPos + W);
			KvRows vView = vCacheLayer.attentionRows(startPos + W);
			GqaWindowAttention.attend(ws.q, kView, vView, startPos, W, ws.attnOut, cfg.numHeads(), cfg.headDim(),
					cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
		}
		attnEvt.windowSize = W;
		attnEvt.startPosition = startPos;
		attnEvt.contextLength = startPos + W;
		attnEvt.commit();

		long t3 = System.nanoTime(); // attention (gqaInto over all W positions) done

		projectWindow(wo[li], woDev, woDevFp32, woQ4Dev, li, ws.attnOut, ws.attnProj, H, H, startPos);

		// First residual — in-place (eliminates x2 allocation)
		ResidualAddEvent residEvt1 = new ResidualAddEvent();
		residEvt1.begin();
		for (int b = 0; b < W; b++) for (int d = 0; d < H; d++) x[b][d] += ws.attnProj[b][d];
		residEvt1.windowSize = W;
		residEvt1.startPosition = startPos;
		residEvt1.dimension = H;
		residEvt1.commit();

		RmsNormEvent normEvt2 = new RmsNormEvent();
		normEvt2.begin();
		rmsNormIntoGpuOrCpu(x, ffnNorm[li], cfg.rmsNormEps(), ws.norm2);
		normEvt2.windowSize = W;
		normEvt2.startPosition = startPos;
		normEvt2.dimension = H;
		normEvt2.commit();

		projectWindow(wGate[li], wGateDev, wGateDevFp32, wGateQ4Dev, li, ws.norm2, ws.gate, I, H, startPos);
		projectWindow(wUp[li],   wUpDev,   wUpDevFp32,   wUpQ4Dev, li, ws.norm2, ws.up,   I, H, startPos);

		SwiGluEvent swigluEvt = new SwiGluEvent();
		swigluEvt.begin();
		for (int b = 0; b < W; b++)
			for (int i = 0; i < I; i++) ws.hidden[b][i] = silu(ws.gate[b][i]) * ws.up[b][i];
		swigluEvt.windowSize = W;
		swigluEvt.startPosition = startPos;
		swigluEvt.dimension = I;
		swigluEvt.commit();

		projectWindow(wDown[li], wDownDev, wDownDevFp32, wDownQ4Dev, li, ws.hidden, ws.ffnOut, H, I, startPos);

		// Second residual — in-place (eliminates x3 allocation)
		ResidualAddEvent residEvt2 = new ResidualAddEvent();
		residEvt2.begin();
		for (int b = 0; b < W; b++) for (int d = 0; d < H; d++) x[b][d] += ws.ffnOut[b][d];
		residEvt2.windowSize = W;
		residEvt2.startPosition = startPos;
		residEvt2.dimension = H;
		residEvt2.commit();

		long t4 = System.nanoTime(); // wo-proj + residual + ffn + residual done

		log.info("[prefill]   layer " + li + " breakdown (ms): qkvProj=" + ms(t0, t1) + " rope+cacheWrite="
				+ ms(t1, t2) + " attention(gqa,W=" + W + ")=" + ms(t2, t3) + " woProj+ffn+residuals=" + ms(t3, t4));

		return x;
	}

	/**
	 * Copies a window's K and V rows into the device mirror, one transfer per tensor,
	 * after the host KV tensors already hold them. Returns the mirror, or null once it
	 * has been retired for running out of device memory: the mirror grows as a
	 * conversation lengthens, and growth cannot be reserved for up front without
	 * pinning memory a short conversation would never use, so it is handled where it
	 * happens. Closing it is what retires it: the array stays mapped under the request,
	 * so the next token finds a closed mirror rather than a freshly allocated empty one,
	 * and this layer's attention stays on the CPU for the rest of the request.
	 */
	private DeviceKvCache appendKvWindow(DeviceKvCache deviceKv, int startPos, float[][] k, float[][] v, int W) {
		try {
			deviceKv.appendWindow(startPos, k, v, W);
			return deviceKv;
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnKvMirrorGrowthFellBackOnce();
			deviceKv.close();
			return null;
		}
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
	 * {@link #transformerLayerBatch} through the prefill-window device region. The
	 * whole layer runs on the device when attention can (see
	 * {@link PrefillWindowRegion.Window#runLayer}); otherwise the region returns Q, K
	 * and V, attention runs here exactly as on the host path, and the region finishes
	 * the layer. The host KV tensors are written from the region's K and V rows before
	 * the device mirror's watermark covers the window, so the mirror stays a copy of
	 * them. The residual stays on the device between layers; the window loop takes it
	 * back at the end. Running out of device memory anywhere in the region redoes the
	 * layer on the host path, from the layer's input, which the region hands back.
	 */
	private float[][] transformerLayerOnDevice(float[][] x, int li, int startPos, SessionKvTensor kCacheLayer,
			SessionKvTensor vCacheLayer, BatchWorkspace ws, DeviceKvCache deviceKv, PrefillWindowRegion.Window win) {
		int W = x.length;
		WindowStepEvent devEvt = WindowStepEvent.start();
		boolean whole;
		try {
			whole = win.runLayer(li, x, startPos, deviceKv, ws.q, ws.k, ws.v, kCacheLayer, vCacheLayer);
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnPrefillRegionFellBackOnce();
			win.recoverLayerInput(x);
			return transformerLayerBatch(x, li, startPos, kCacheLayer, vCacheLayer, ws, deviceKv, null);
		}
		devEvt.end(WindowStepEvent.DEVICE_LAYER, W, startPos);

		if (!whole && !prefillRegion.ropeOnDevice()) {
			RopeEvent ropeEvt = new RopeEvent();
			ropeEvt.begin();
			for (int b = 0; b < W; b++) {
				rope(ws.q[b], startPos + b, cfg.numHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
				rope(ws.k[b], startPos + b, cfg.numKvHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
			}
			ropeEvt.windowSize = W;
			ropeEvt.startPosition = startPos;
			ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
			ropeEvt.commit();
		}

		WindowStepEvent kvEvt = WindowStepEvent.start();
		if (!whole) // a whole-layer window's K and V went into the host tensors inside the region
			for (int b = 0; b < W; b++) {
				kCacheLayer.writeToken(startPos + b, ws.k[b]);
				vCacheLayer.writeToken(startPos + b, ws.v[b]);
			}
		if (whole)
			deviceKv.markWritten(startPos, W);
		else if (deviceKv != null && deviceKv.live())
			deviceKv = appendKvWindow(deviceKv, startPos, ws.k, ws.v, W);
		kvEvt.end(WindowStepEvent.KV_WRITE, W, startPos);
		if (whole)
			return x;

		AttentionEvent attnEvt = new AttentionEvent();
		attnEvt.begin();
		boolean gpuAttnDispatched = false;
		if (deviceKv != null && deviceKv.readableThrough(startPos + W)) {
			int[] seqLens = new int[W];
			DeviceKvCache[] kvPerB = new DeviceKvCache[W];
			for (int b = 0; b < W; b++) {
				seqLens[b] = startPos + b + 1;
				kvPerB[b] = deviceKv;
			}
			try {
				gpuAttnDispatched = gqaGpu.attendBatched(kvPerB, ws.q, seqLens, ws.attnOut,
						cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
			} catch (IllegalStateException ex) {
				if (!GpuLayerOffload.isVramOom(ex))
					throw ex;
				warnGpuAttentionFellBackOnce();
				deviceKv.close();
				gpuAttnDispatched = false;
			}
		}
		if (!gpuAttnDispatched) {
			KvRows kView = kCacheLayer.attentionRows(startPos + W);
			KvRows vView = vCacheLayer.attentionRows(startPos + W);
			GqaWindowAttention.attend(ws.q, kView, vView, startPos, W, ws.attnOut, cfg.numHeads(), cfg.headDim(),
					cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
		}
		attnEvt.windowSize = W;
		attnEvt.startPosition = startPos;
		attnEvt.contextLength = startPos + W;
		attnEvt.commit();

		WindowStepEvent finishEvt = WindowStepEvent.start();
		try {
			win.finishLayer(li, ws.attnOut, x);
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnPrefillRegionFellBackOnce();
			win.recoverLayerInput(x);
			return transformerLayerBatch(x, li, startPos, kCacheLayer, vCacheLayer, ws, deviceKv, null);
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
			log.warning("Llama: out of device memory in the prefill-window device region - this window's layer runs"
					+ " on the host path between device matmuls. Lower --gpu-layers to leave the region room.");
	}

	private static double ms(long fromNanos, long toNanos) {
		return (toNanos - fromNanos) / 1_000_000.0;
	}

	/** A decode batch's attention for one request: {@link GqaMath#attendPooledAsSerial}, its single-request decode's bits. */
	private void decodeBatchAttend(float[] q, KvRows kCache, KvRows vCache, int seqLen, float[] out, int window) {
		GqaMath.attendPooledAsSerial(q, kCache, vCache, seqLen, out, cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(),
				cfg.kvDim(), window);
	}

	/**
	 * Write Y = A * X for a batch directly into pre-allocated rows {@code Y[b]}.
	 *
	 * <p>CPU Q4_K / Q8_0 path: true weight-stationary GEMM. Each quantized
	 * weight block is dequantised <em>once</em>, dot-producted against all B
	 * input vectors while the block is still in L1/L2 cache, then discarded.
	 * This reduces DRAM weight reads from B × weight_bytes to 1 × weight_bytes —
	 * the actual compute speedup for prefill on bandwidth-bound CPU hardware.
	 *
	 * <p>GPU paths: the backend's non-allocating batched form writes straight into
	 * {@code Y}, so no result batch is allocated or copied per matmul.
	 */
	/** {@link #sgemmLayerInto} inside a {@code juno.WindowStep} projection span, for the prefill window. */
	private void projectWindow(GgufReader.QuantizedTensor quant,
			DeviceHalfMatrix[] devHalf, DeviceFloatMatrix[] devFp32, DeviceQ4KMatrix[] devQ4,
			int li, float[][] X, float[][] Y, int rows, int cols, int startPos) {
		WindowStepEvent evt = WindowStepEvent.start();
		sgemmLayerInto(quant, devHalf, devFp32, devQ4, li, X, Y, rows, cols);
		evt.end(WindowStepEvent.PROJECTION, X.length, startPos);
	}

	private void sgemmLayerInto(GgufReader.QuantizedTensor quant,
			DeviceHalfMatrix[] devHalf, DeviceFloatMatrix[] devFp32, DeviceQ4KMatrix[] devQ4,
			int li, float[][] X, float[][] Y, int rows, int cols) {
		sgemmLayerInto(quant, devHalf, devFp32, devQ4, li, X, Y, rows, cols, false);
	}

	/**
	 * {@link #sgemmLayerInto} for one decode step of several requests ({@code X} holds one row per request): where
	 * the CPU integer kernels run, each row is computed by {@link CpuIntegerDecodeBatch}, bit for bit the
	 * single-request decode's, so a request's output does not depend on what else is in its batch.
	 */
	private void decodeBatchLayerInto(GgufReader.QuantizedTensor quant,
			DeviceHalfMatrix[] devHalf, DeviceFloatMatrix[] devFp32, DeviceQ4KMatrix[] devQ4,
			int li, float[][] X, float[][] Y, int rows, int cols) {
		sgemmLayerInto(quant, devHalf, devFp32, devQ4, li, X, Y, rows, cols, true);
	}

	private void sgemmLayerInto(GgufReader.QuantizedTensor quant,
			DeviceHalfMatrix[] devHalf, DeviceFloatMatrix[] devFp32, DeviceQ4KMatrix[] devQ4,
			int li, float[][] X, float[][] Y, int rows, int cols, boolean decodeBatch) {
		// A device matmul can still run out of device memory: the batched path grows
		// window-sized scratch (and a whole FP16 weight matrix when the tiled K-quant
		// kernel is unavailable), and a request wide enough to take that path may
		// arrive when the card is fuller than it was at upload time. The upload reserve (see DeviceScratchBudget) is what
		// should prevent it; this is the net under that, so a reserve that turns out
		// to be too small costs throughput on one matmul instead of ending the
		// process. The CPU weight-stationary path below is the same fallback a
		// never-uploaded layer takes.
		try {
			if (devQ4 != null && devQ4[li] != null) {
				backend.sgemmInto(devQ4[li], X, Y);
				return;
			}
			if (devHalf != null && devHalf[li] != null) {
				backend.sgemmInto(devHalf[li], X, Y);
				return;
			}
			if (devFp32 != null && devFp32[li] != null) {
				backend.sgemmInto(devFp32[li], X, Y);
				return;
			}
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			warnDeviceMatmulFellBackOnce(li);
		}
		if (decodeBatch && CpuKernelSelection.integerMatVec(quant.type())) {
			CpuIntegerDecodeBatch.matmulInto(quant, X, Y, 0, rows, cols);
			return;
		}
		if (CpuKernelSelection.integerGemm(quant.type(), cols)) {
			CpuIntegerGemm.sgemmInto(quant, X, Y, 0, rows, cols);
			return;
		}
		switch (quant.type()) {
		case 12 -> sgemmQ4KWeightStationary(quant.data(), X, Y, 0, rows, cols);
		case 13 -> sgemmQ5KWeightStationary(quant.data(), X, Y, 0, rows, cols);
		case 8  -> sgemmQ8_0WeightStationary(quant.data(), X, Y, 0, rows, cols);
		default -> { for (int b = 0; b < X.length; b++) matVecInto(quant, X[b], Y[b], rows, cols); }
		}
	}

	/**
	 * Per-thread block-dequantization scratch for the float weight-stationary kernels:
	 * their rows run on the CPU worker pool, whose threads persist, so each thread
	 * allocates its block buffer once instead of once per row.
	 */
	private static final ThreadLocal<float[]> DEQUANT_SCRATCH = ThreadLocal.withInitial(() -> new float[256]);

	private static float[] dequantScratch(int n) {
		float[] b = DEQUANT_SCRATCH.get();
		if (b.length < n) {
			b = new float[n];
			DEQUANT_SCRATCH.set(b);
		}
		return b;
	}

	/**
	 * True weight-stationary batched Q4_K matmul: reads each 256-element
	 * quantised block once, dequantises it into a 1 KB float[] that fits in L1
	 * cache, then accumulates dot products against all B input vectors before
	 * advancing to the next block. Rows are processed in parallel via
	 * {@link SimdThreadPool}.
	 *
	 * <p>Memory bandwidth: B × weight_bytes (old) → weight_bytes + B × input_bytes
	 * (new). For B=416, H=2048, that is a ~100× reduction in DRAM weight reads.
	 */
	static void sgemmQ4KWeightStationary(MemorySegment weights, float[][] X, float[][] Y,
			int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 144;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		final int B = X.length;
		final int rows = rowEnd - rowStart;

		// Zero the output rows before accumulating
		for (int b = 0; b < B; b++) java.util.Arrays.fill(Y[b], 0, rows, 0f);

		SimdThreadPool.forEachRow(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			// Per-thread dequant scratch (see dequantScratch), reused across rows and blocks.
			// 256 floats = 1 KB — stays in L1 cache while multiplied against B inputs.
			float[] dq = dequantScratch(BLOCK_SIZE);

			for (int blk = 0; blk < blocksPerRow; blk++) {
				int bo     = rowByteOffset + blk * BLOCK_BYTES;
				int scBase = bo + 4;
				int qsBase = bo + 16;
				float d    = GgufReader.f16ToF32(readLE16(raw, bo));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 2));

				// Dequantise 256 nibbles into dq[] — done once per block
				int qi = 0;
				for (int g = 0; g < BLOCK_SIZE; g += 64) {
					int s0 = g / 32;
					int s1 = s0 + 1;
					float scale0 = d * q4kScaleRaw(raw, scBase, s0);
					float min0   = dmin * q4kMinRaw(raw, scBase, s0);
					float scale1 = d * q4kScaleRaw(raw, scBase, s1);
					float min1   = dmin * q4kMinRaw(raw, scBase, s1);
					for (int i = 0; i < 32; i++) {
						dq[g + i]      = scale0 * (raw[qsBase + qi + i] & 0x0F) - min0;
						dq[g + 32 + i] = scale1 * ((raw[qsBase + qi + i] >> 4) & 0x0F) - min1;
					}
					qi += 32;
				}

				// Multiply dq[] against all B input vectors while it is in L1.
				// Inline scalar accumulate — see VectorQuantKernels.policySummary()
				// (VectorQuantKernels.dot is not used on this hot path).
				int xBase = blk * BLOCK_SIZE;
				for (int p = 0; p < B; p++) {
					float acc = 0f;
					float[] xp = X[p];
					for (int i = 0; i < BLOCK_SIZE; i++)
						acc += dq[i] * xp[xBase + i];
					Y[p][r] += acc;
				}
			}
		});
	}

	/**
	 * True weight-stationary batched Q8_0 matmul: reads each 32-element
	 * quantised block once, scales it to floats, dot-products against all B
	 * inputs, then advances. Same principle as {@link #sgemmQ4KWeightStationary}.
	 */
	static void sgemmQ8_0WeightStationary(MemorySegment weights, float[][] X, float[][] Y,
			int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE  = 32;
		final int BLOCK_BYTES = 34;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		final int B = X.length;
		final int rows = rowEnd - rowStart;

		for (int b = 0; b < B; b++) java.util.Arrays.fill(Y[b], 0, rows, 0f);

		SimdThreadPool.forEachRow(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float[] dq = dequantScratch(BLOCK_SIZE);

			for (int blk = 0; blk < blocksPerRow; blk++) {
				int bo    = rowByteOffset + blk * BLOCK_BYTES;
				float sc  = GgufReader.f16ToF32(readLE16(raw, bo));
				// Dequant: SIMD widen-and-scale via VectorQuantKernels when
				// self-verified available on this JVM, scalar-equivalent
				// fallback otherwise (see VectorQuantKernels.dequantizeQ8_0).
				if (!VectorQuantKernels.dequantizeQ8_0(raw, bo + 2, sc, dq)) {
					for (int i = 0; i < BLOCK_SIZE; i++) dq[i] = sc * raw[bo + 2 + i];
				}

				// Inline scalar accumulate — see VectorQuantKernels.policySummary().
				int xBase = blk * BLOCK_SIZE;
				for (int p = 0; p < B; p++) {
					float acc = 0f;
					float[] xp = X[p];
					for (int i = 0; i < BLOCK_SIZE; i++)
						acc += dq[i] * xp[xBase + i];
					Y[p][r] += acc;
				}
			}
		});
	}

	/**
	 * True weight-stationary batched Q5_K matmul: reads each 256-element
	 * quantised block once, dequantises it into a 1 KB float[] that fits in L1
	 * cache, then accumulates dot products against all B input vectors before
	 * advancing to the next block. Same principle as
	 * {@link #sgemmQ4KWeightStationary}, extended for Q5_K's extra 32-byte
	 * high-bit plane ({@code qh}) that widens each 4-bit low nibble
	 * ({@code qs}) to a 5-bit value — mirrors the per-vector reference
	 * {@link #matVecQ5Kraw} block-for-block, only replacing "dot-product
	 * against one x" with "dequantise once, dot-product against every x in
	 * the batch".
	 */
	static void sgemmQ5KWeightStationary(MemorySegment weights, float[][] X, float[][] Y,
			int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 176;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		final int B = X.length;
		final int rows = rowEnd - rowStart;

		for (int b = 0; b < B; b++) java.util.Arrays.fill(Y[b], 0, rows, 0f);

		SimdThreadPool.forEachRow(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			// Per-thread dequant scratch (see dequantScratch), reused across rows and blocks.
			// 256 floats = 1 KB — stays in L1 cache while multiplied against B inputs.
			float[] dq = dequantScratch(BLOCK_SIZE);

			for (int blk = 0; blk < blocksPerRow; blk++) {
				int bo     = rowByteOffset + blk * BLOCK_BYTES;
				int scBase = bo + 4;  // 12 scale bytes [bo+4, bo+15]
				int qhBase = bo + 16; // 32 hi-bit bytes [bo+16, bo+47]
				int qsBase = bo + 48; // 128 nibble bytes [bo+48, bo+175]
				float d    = GgufReader.f16ToF32(readLE16(raw, bo));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 2));

				// Dequantise 256 5-bit values into dq[] — done once per block
				int qi = 0;
				for (int g = 0; g < 4; g++) {
					int s0 = g * 2;
					int s1 = s0 + 1;
					float scale0 = d * q4kScaleRaw(raw, scBase, s0);
					float min0   = dmin * q4kMinRaw(raw, scBase, s0);
					float scale1 = d * q4kScaleRaw(raw, scBase, s1);
					float min1   = dmin * q4kMinRaw(raw, scBase, s1);
					int hiBit0 = g * 2;
					int hiBit1 = g * 2 + 1;
					int base = g * 64;

					for (int l = 0; l < 32; l++) {
						int lo = raw[qsBase + qi + l] & 0x0F;
						int hi = (raw[qhBase + l] >>> hiBit0) & 1;
						dq[base + l] = scale0 * (lo | (hi << 4)) - min0;
					}
					for (int l = 0; l < 32; l++) {
						int lo = (raw[qsBase + qi + l] >>> 4) & 0x0F;
						int hi = (raw[qhBase + l] >>> hiBit1) & 1;
						dq[base + 32 + l] = scale1 * (lo | (hi << 4)) - min1;
					}
					qi += 32;
				}

				// Inline scalar accumulate — see VectorQuantKernels.policySummary().
				int xBase = blk * BLOCK_SIZE;
				for (int p = 0; p < B; p++) {
					float acc = 0f;
					float[] xp = X[p];
					for (int i = 0; i < BLOCK_SIZE; i++)
						acc += dq[i] * xp[xBase + i];
					Y[p][r] += acc;
				}
			}
		});
	}
	private float[][] sgemmLayer(GgufReader.QuantizedTensor quant,
			DeviceHalfMatrix[] devHalf, DeviceFloatMatrix[] devFp32,
			int li, float[][] X, int rows, int cols) {
		if (devHalf != null && devHalf[li] != null) return backend.sgemm(devHalf[li], X);
		if (devFp32 != null && devFp32[li] != null) return backend.sgemm(devFp32[li], X);
		// CPU quantized: B sequential matVecs over the same weight bytes
		int B = X.length;
		float[][] Y = new float[B][];
		for (int b = 0; b < B; b++) Y[b] = matVec(quant, X[b], rows, cols);
		return Y;
	}

	// ── Transformer forward pass ──────────────────────────────────────────────

	/**
	 * Get the initial hidden state for this node: - First node: look up token
	 * embedding from tokenIds - Subsequent nodes: use the incoming activations
	 * directly
	 */
	private float[] getInitialActivation(ForwardRequest request) {
		// hasEmbeddings alone is not sufficient: this node is *capable* of an
		// embedding lookup, but a caller (e.g. VisionAwareForwardPassHandler
		// splicing in CLIP patch vectors for image tokens) may still hand node 0
		// a pre-computed activations request instead of raw token IDs.
		// request.isFirstNode() (tokenIds != null) is the authoritative signal
		// for which payload this specific request actually carries.
		if (hasEmbeddings && request.isFirstNode()) {
			// Use the last token in the sequence (we process one token at a time)
			int[] tokenIds = request.tokenIds();
			int tokenId = tokenIds[tokenIds.length - 1];
			tokenId = Math.max(0, Math.min(tokenId, cfg.vocabSize() - 1));
			float[] x = new float[cfg.hiddenDim()];
			int base = tokenId * cfg.hiddenDim();
			System.arraycopy(tokenEmbd, base, x, 0, cfg.hiddenDim());
			return x;
		} else {
			// Copy incoming activations so we don't mutate the caller's array
			float[] x = new float[request.activations().length];
			System.arraycopy(request.activations(), 0, x, 0, x.length);
			return x;
		}
	}

	/** Run all assigned transformer layers in sequence. */
	private float[] runLayers(float[] x, String requestId, int pos) {
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();

		boolean isNew = !kvCacheK.containsKey(requestId) && kvCacheK.putIfAbsent(requestId, newKLayers(requestId, L)) == null;
		kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));

		SessionKvTensor[] kCache = kvCacheK.get(requestId);
		SessionKvTensor[] vCache = kvCacheV.get(requestId);
		DeviceKvCache[] devCache = deviceLayersFor(requestId, L);

		NodeKVCacheAdapter a = kvAdapter;
		if (isNew && pos > 0 && a != null) {
			for (int li = 0; li < L; li++) {
				int absLayer = startLayer + li;
				final int i = li;
				a.tryRestore(requestId, absLayer, kvDim).ifPresent(pair -> restoreLayer(kCache[i], vCache[i], pair, kvDim));
			}
		}

		for (int li = 0; li < L; li++) {
			kCache[li].ensureCapacity(pos);
			vCache[li].ensureCapacity(pos);
		}

		// One device region for the whole token: a layer the region runs whole leaves
		// its output there, and the next layer reads it without an upload.
		try (ResidentQkvPath.Lease lease = residentQkv != null ? residentQkv.lease() : null) {
			for (int li = 0; li < L; li++) {
				DeviceKvCache dev = (devCache != null && layerGpuResident(li) && devCache[li].live())
						? devCache[li]
						: null;
				x = transformerLayer(x, li, pos, kCache[li], vCache[li], dev, lease);
			}
		}
		if (residentQkv != null && residentQkv.ownsResult(x))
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

	private SessionKvTensor[] newKLayers(String requestId, int L) {
		return kvLayout.newKLayers(requestId, L);
	}

	private SessionKvTensor[] newVLayers(String requestId, int L) {
		return kvLayout.newVLayers(requestId, L);
	}

	/**
	 * Lazily allocates the device-resident KV mirror for {@code requestId}, or
	 * returns {@code null} when {@code --gpu-attention} is inactive. Mirrors the
	 * {@code kvCacheK}/{@code kvCacheV} lazy-allocation pattern; freed in {@link #evict}.
	 */
	private DeviceKvCache[] deviceLayersFor(String requestId, int L) {
		if (gqaGpu == null)
			return null;
		try {
			return kvCacheDev.computeIfAbsent(requestId, k -> gqaGpu.newLayers(L, cfg.kvDim(), deviceKvFormats));
		} catch (IllegalStateException ex) {
			if (!GpuLayerOffload.isVramOom(ex))
				throw ex;
			// No device mirror for this request, so attention runs on the CPU for it
			// -- the same path a handler without --gpu-attention takes. Safe here and
			// only here: nothing has been written to a device mirror yet, so no KV
			// history is lost. The lambda returning exceptionally leaves no mapping,
			// so a later request may still get one if memory frees up.
			warnKvMirrorFellBackOnce();
			return null;
		}
	}

	/**
	 * Retires every mirror in a layer's batch, freeing the device memory. The host
	 * KV tensors keep the full history, so the affected requests simply continue
	 * with CPU attention.
	 *
	 * <p>Retiring is closing, never unmapping: the array stays under its request in
	 * {@code kvCacheDev} so the next token finds a closed mirror instead of the
	 * empty one {@code computeIfAbsent} would allocate in its place. Device memory
	 * is not zeroed, so that replacement would be read as history and would turn a
	 * throughput fallback into wrong output.
	 */
	private void retireMirrors(DeviceKvCache[] mirrors) {
		if (mirrors == null)
			return;
		for (DeviceKvCache d : mirrors)
			if (d != null)
				d.close();
	}

	/** Logs the first GPU-attention fallback only; this sits on the hot path. */
	private void warnGpuAttentionFellBackOnce() {
		if (gpuAttentionFallbackWarned.compareAndSet(false, true))
			log.warning("Llama: out of device memory in the GPU attention kernel"
					+ " — attention continues on the CPU, which holds the same history."
					+ " Lower --gpu-layers, or pass --gpu-attention off.");
	}

	/** Logs the first KV-mirror growth fallback only; this sits on the hot path. */
	private void warnKvMirrorGrowthFellBackOnce() {
		if (kvMirrorGrowthWarned.compareAndSet(false, true))
			log.warning("Llama: out of device memory growing the attention KV mirror"
					+ " — attention continues on the CPU, which holds the same history."
					+ " Lower --gpu-layers, or pass --gpu-attention off, to keep it on the GPU.");
	}

	/** Logs the first KV-mirror fallback only; this sits on the per-request path. */
	private void warnKvMirrorFellBackOnce() {
		if (kvMirrorFallbackWarned.compareAndSet(false, true))
			log.warning("Llama: out of device memory for the attention KV mirror"
					+ " — running attention on the CPU for this request."
					+ " Lower --gpu-layers, or pass --gpu-attention off.");
	}

	/**
	 * Whether layer {@code li}'s Q/K/V projections are GPU-resident — the same
	 * null-check triple {@link #sgemmLayerInto} uses to pick GPU vs CPU per layer,
	 * reused here so the GPU-resident attention path activates on exactly the
	 * layers whose Q/K/V it can actually read without a partial-offload mismatch.
	 */
	private boolean layerGpuResident(int li) {
		return (wqQ4Dev != null && wqQ4Dev[li] != null)
				|| (wqDev != null && wqDev[li] != null)
				|| (wqDevFp32 != null && wqDevFp32[li] != null);
	}

	private void restoreLayer(SessionKvTensor k, SessionKvTensor v, NodeKVCacheAdapter.KvPair pair, int kvDim) {
		int seqLen = pair.k().length / kvDim;
		k.loadFloatPrefix(pair.k(), seqLen);
		v.loadFloatPrefix(pair.v(), seqLen);
	}

	/** Package-private for testing: the request's host K (index 0) and V (index 1) layers, or null. */
	SessionKvTensor[][] hostKv(String requestId) {
		SessionKvTensor[] k = kvCacheK.get(requestId);
		return k == null ? null : new SessionKvTensor[][] { k, kvCacheV.get(requestId) };
	}

	/** Package-private for testing: retire the request's device mirrors, so it attends on the host. */
	void retireDeviceKv(String requestId) {
		retireMirrors(kvCacheDev.get(requestId));
	}

	/** Package-private for testing: each layer's device-mirror watermark, -1 where closed; null without mirrors. */
	int[] deviceKvWatermarks(String requestId) {
		DeviceKvCache[] dev = kvCacheDev.get(requestId);
		if (dev == null)
			return null;
		int[] out = new int[dev.length];
		for (int i = 0; i < dev.length; i++)
			out[i] = dev[i].live() ? dev[i].validTokens() : -1;
		return out;
	}

	/** Package-private for testing: allocated KV cache slots for a request. */
	int kvCacheAllocatedSlots(String requestId) {
		SessionKvTensor[] k = kvCacheK.get(requestId);
		return (k == null || k.length == 0) ? 0 : k[0].capacityTokens();
	}

	/**
	 * The attention entry op at a time: RMS norm, the Q/K/V projection (plus
	 * biases), then RoPE on Q and K. Returns {q, k, v}.
	 */
	private final ThreadLocal<CpuDecodeScratch> decodeScratch = ThreadLocal.withInitial(this::newDecodeScratch);

	private CpuDecodeScratch newDecodeScratch() {
		return new CpuDecodeScratch(cfg);
	}

	private float[][] normProjectRope(float[] x, int li, int pos) {
		int H = cfg.hiddenDim();
		float[] q;
		float[] k;
		float[] v;
		CpuDecodeScratch ds = decodeScratch.get();
		RmsNormEvent normEvt1 = new RmsNormEvent();
		normEvt1.begin();
		float[] xNorm = rmsNormGpu != null ? rmsNormGpuOrCpu(x, attnNorm[li], cfg.rmsNormEps())
				: rmsNormIntoReturn(x, attnNorm[li], cfg.rmsNormEps(), ds.xNorm);
		normEvt1.windowSize = 1;
		normEvt1.startPosition = pos;
		normEvt1.dimension = H;
		normEvt1.commit();

		// Project to Q, K, V (shared activation upload when all three are device-resident)
		float[][] qkv = matVecProjectionSameX(
				wq[li], wk[li], wv[li],
				wqQ4Dev, wkQ4Dev, wvQ4Dev,
				wqDev, wkDev, wvDev,
				wqDevFp32, wkDevFp32, wvDevFp32,
				li, xNorm);
		if (qkv != null) {
			q = qkv[0];
			k = qkv[1];
			v = qkv[2];
		} else {
			q = matVecProjectionInto(wq[li], wqQ4Dev, wqDev, wqDevFp32, li, xNorm, ds.q, H, H);
			k = matVecProjectionInto(wk[li], wkQ4Dev, wkDev, wkDevFp32, li, xNorm, ds.k, cfg.kvDim(), H);
			v = matVecProjectionInto(wv[li], wvQ4Dev, wvDev, wvDevFp32, li, xNorm, ds.v, cfg.kvDim(), H);
		}

		if (bq != null) {
			addInPlace(q, bq[li]);
			addInPlace(k, bk[li]);
			addInPlace(v, bv[li]);
		}

		// Rotary position embeddings on Q and K
		RopeEvent ropeEvt = new RopeEvent();
		ropeEvt.begin();
		rope(q, pos, cfg.numHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
		rope(k, pos, cfg.numKvHeads(), cfg.headDim(), cfg.ropeTheta(), ropePairing);
		ropeEvt.windowSize = 1;
		ropeEvt.startPosition = pos;
		ropeEvt.dimension = cfg.numHeads() * cfg.headDim() + cfg.numKvHeads() * cfg.headDim();
		ropeEvt.commit();
		return new float[][] { q, k, v };
	}

	/**
	 * Single transformer layer: attention + FFN, both with residual connections.
	 */
	private float[] transformerLayer(float[] x, int li, int pos,
			SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer, DeviceKvCache deviceKv, ResidentQkvPath.Lease lease) {
		int H = cfg.hiddenDim();

		// ── Attention sub-layer ───────────────────────────────────────────────
		// The device region runs norm, projection and RoPE with one upload and one
		// download, and with a mirror it can attend through, the KV append and
		// attention too; its arrays belong to this thread's region until its next call.
		float[] q;
		float[] k;
		float[] v;
		float[] attnOut = null;
		ResidentQkvPath.Output resident = null;
		if (residentQkv != null && residentQkv.eligible(li)) {
			DeviceKvCache regionKv = residentQkv.attendsOnDevice() && deviceKv != null
					&& deviceKv.readableThrough(pos) ? deviceKv : null;
			if (regionKv != null) {
				// Grown here, not inside the region, so running out of device memory
				// retires the mirror before any of the layer's device work is issued.
				try {
					regionKv.ensureCapacity(pos);
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					warnKvMirrorGrowthFellBackOnce();
					deviceKv.close();
					deviceKv = null;
					regionKv = null;
				}
			}
			resident = residentQkv.run(li, x, pos, regionKv, lease);
		}
		if (resident != null) {
			q = resident.q;
			k = resident.k;
			v = resident.v;
			if (resident.attended)
				attnOut = resident.attn;
		} else {
			float[][] qkvRotated = normProjectRope(x, li, pos);
			q = qkvRotated[0];
			k = qkvRotated[1];
			v = qkvRotated[2];
		}

		// CPU tensors first and unconditionally, as in the batched path: the device
		// cache mirrors them, so it can be given up at any point without losing KV.
		kCacheLayer.writeToken(pos, k);
		vCacheLayer.writeToken(pos, v);
		if (attnOut != null) {
			// The region already cast the row into the mirror; it becomes readable now
			// that the host tensors hold it too.
			deviceKv.markWritten(pos, 1);
			if (resident.layerDone)
				return resident.layer; // the region ran the rest of the layer as well
		} else if (deviceKv != null) {
			try {
				deviceKv.appendToken(pos, k, v);
			} catch (IllegalStateException ex) {
				if (!GpuLayerOffload.isVramOom(ex))
					throw ex;
				warnKvMirrorGrowthFellBackOnce();
				deviceKv.close();
				deviceKv = null;
			}
		}

		int seqLen = pos + 1;
		if (attnOut == null) {
			AttentionEvent attnEvt = new AttentionEvent();
			attnEvt.begin();
			if (deviceKv != null && deviceKv.readableThrough(seqLen)) {
				float[][] outBatch = new float[1][];
				// Guarded at the dispatch boundary -- see the batched path.
				try {
					boolean dispatched = gqaGpu.attendBatched(
							new DeviceKvCache[] { deviceKv }, new float[][] { q }, new int[] { seqLen }, outBatch,
							cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
					if (dispatched)
						attnOut = outBatch[0];
				} catch (IllegalStateException ex) {
					if (!GpuLayerOffload.isVramOom(ex))
						throw ex;
					warnGpuAttentionFellBackOnce();
					deviceKv.close();
					attnOut = null;
				}
			}
			if (attnOut == null) {
				KvRows kView = kCacheLayer.attentionRows(seqLen);
				KvRows vView = vCacheLayer.attentionRows(seqLen);
				CpuDecodeScratch ds = decodeScratch.get();
				GqaMath.attend(q, kView, vView, seqLen, ds.attnOut, ds.scores(seqLen),
						cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), layerWindows[li]);
				attnOut = ds.attnOut;
			}
			attnEvt.windowSize = 1;
			attnEvt.startPosition = pos;
			attnEvt.contextLength = seqLen;
			attnEvt.commit();
		}

		// Output projection + residual. The residual stream lives in the scratch: x2
		// overwrites this layer's input once that input has been read.
		CpuDecodeScratch ds = decodeScratch.get();
		float[] attnProj = matVecProjectionInto(wo[li], woQ4Dev, woDev, woDevFp32, li, attnOut, ds.attnProj, H, H);
		ResidualAddEvent residEvt1 = new ResidualAddEvent();
		residEvt1.begin();
		float[] x2 = ds.resid;
		for (int i = 0; i < H; i++)
			x2[i] = x[i] + attnProj[i];
		residEvt1.windowSize = 1;
		residEvt1.startPosition = pos;
		residEvt1.dimension = H;
		residEvt1.commit();

		// ── FFN sub-layer ─────────────────────────────────────────────────────
		RmsNormEvent normEvt2 = new RmsNormEvent();
		normEvt2.begin();
		float[] xNorm2 = rmsNormGpu != null ? rmsNormGpuOrCpu(x2, ffnNorm[li], cfg.rmsNormEps())
				: rmsNormIntoReturn(x2, ffnNorm[li], cfg.rmsNormEps(), ds.xNorm);
		normEvt2.windowSize = 1;
		normEvt2.startPosition = pos;
		normEvt2.dimension = H;
		normEvt2.commit();
		float[] ffnOut = ffn(xNorm2, li, pos, ds);
		ResidualAddEvent residEvt2 = new ResidualAddEvent();
		residEvt2.begin();
		float[] out = x2;
		for (int i = 0; i < H; i++)
			out[i] += ffnOut[i];
		residEvt2.windowSize = 1;
		residEvt2.startPosition = pos;
		residEvt2.dimension = H;
		residEvt2.commit();
		return out;
	}

	/** SwiGLU feed-forward: silu(gate(x)) * up(x) → down. */
	private float[] ffn(float[] x, int li, int pos, CpuDecodeScratch ds) {
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		float[] gate;
		float[] up;
		float[][] gateUp = matVecProjectionSameX(
				wGate[li], wUp[li], null,
				wGateQ4Dev, wUpQ4Dev, null,
				wGateDev, wUpDev, null,
				wGateDevFp32, wUpDevFp32, null,
				li, x);
		if (gateUp != null) {
			gate = gateUp[0];
			up = gateUp[1];
		} else {
			gate = matVecProjectionInto(wGate[li], wGateQ4Dev, wGateDev, wGateDevFp32, li, x, ds.gate, I, H);
			up = matVecProjectionInto(wUp[li], wUpQ4Dev, wUpDev, wUpDevFp32, li, x, ds.up, I, H);
		}
		// SiLU(gate) * up
		SwiGluEvent swigluEvt = new SwiGluEvent();
		swigluEvt.begin();
		float[] hidden = ds.hidden;
		for (int i = 0; i < I; i++)
			hidden[i] = silu(gate[i]) * up[i];
		swigluEvt.windowSize = 1;
		swigluEvt.startPosition = pos;
		swigluEvt.dimension = I;
		swigluEvt.commit();
		return matVecProjectionInto(wDown[li], wDownQ4Dev, wDownDev, wDownDevFp32, li, hidden, ds.ffnOut, H, I);
	}

	/** Final RMS norm + output projection → float[vocabSize] logits. */
	private float[] outputProjection(float[] x) {
		return outputProjectionBatch(new float[][] { x })[0];
	}

	/** The decode step's LM head: every row bit for bit its single-request logits, at any batch width. */
	private float[][] outputProjectionDecode(float[][] x) {
		if (outputProjQ4Dev == null)
			return outputProjectionBatch(x);
		float[][] xNorm = new float[x.length][];
		for (int b = 0; b < x.length; b++)
			xNorm[b] = rmsNorm(x[b], outputNorm, cfg.rmsNormEps());
		return backend.sgemmDecode(outputProjQ4Dev, xNorm);
	}

	/** Batched LM head: one GEMM over N decode streams when the backend supports it. */
	private float[][] outputProjectionBatch(float[][] x) {
		int N = x.length;
		int H = cfg.hiddenDim();
		float[][] xNorm = new float[N][];
		for (int b = 0; b < N; b++)
			xNorm[b] = rmsNorm(x[b], outputNorm, cfg.rmsNormEps());
		if (outputProjQ4Dev != null)
			return backend.sgemm(outputProjQ4Dev, xNorm);
		if (outputProjDev != null)
			return backend.sgemm(outputProjDev, xNorm);
		if (outputProjDevFp32 != null)
			return backend.sgemm(outputProjDevFp32, xNorm);
		float[][] logits = new float[N][];
		for (int b = 0; b < N; b++)
			logits[b] = matVec(outputProj, xNorm[b], cfg.vocabSize(), H);
		return logits;
	}

	// ── Math primitives ───────────────────────────────────────────────────────

	/**
	 * RMS normalisation: x_norm[i] = w[i] * x[i] / rms(x) rms(x) = sqrt(mean(x^2) +
	 * eps)
	 */
	static float[] rmsNorm(float[] x, float[] w, float eps) {
		int n = x.length;
		float ss = 0f;
		for (float v : x)
			ss += v * v;
		float scale = 1f / (float) Math.sqrt(ss / n + eps);
		float[] out = new float[n];
		for (int i = 0; i < n; i++)
			out[i] = w[i] * x[i] * scale;
		return out;
	}

	/**
	 * Zero-allocation variant of {@link #rmsNorm}: writes into {@code out} instead
	 * of allocating. Used by {@link #transformerLayerBatch} to reuse workspace rows.
	 */
	/** {@link #rmsNormInto} returning {@code out}. */
	static float[] rmsNormIntoReturn(float[] x, float[] w, float eps, float[] out) {
		rmsNormInto(x, w, eps, out);
		return out;
	}

	static void rmsNormInto(float[] x, float[] w, float eps, float[] out) {
		int n = x.length;
		float ss = 0f;
		for (float v : x) ss += v * v;
		float scale = 1f / (float) Math.sqrt(ss / n + eps);
		for (int i = 0; i < n; i++) out[i] = w[i] * x[i] * scale;
	}

	/**
	 * GPU-dispatched {@link #rmsNorm} for a single row, falling back to the scalar
	 * CPU path when {@link #rmsNormGpu} is unavailable (no CUDA backend, or the
	 * kernel failed to load).
	 */
	private float[] rmsNormGpuOrCpu(float[] x, float[] w, float eps) {
		if (rmsNormGpu != null) {
			float[][] out = new float[1][];
			if (rmsNormGpu.normalizeBatch(new float[][] { x }, w, eps, out))
				return out[0];
		}
		return rmsNorm(x, w, eps);
	}

	/**
	 * GPU-dispatched {@link #rmsNormInto} for a batch of rows sharing one weight
	 * vector, falling back per-row to the scalar CPU path when {@link #rmsNormGpu}
	 * is unavailable.
	 */
	private void rmsNormIntoGpuOrCpu(float[][] x, float[] w, float eps, float[][] out) {
		if (rmsNormGpu != null && rmsNormGpu.normalizeBatch(x, w, eps, out))
			return;
		for (int b = 0; b < x.length; b++)
			rmsNormInto(x[b], w, eps, out[b]);
	}

	// ── Backend dispatch ─────────────────────────────────────────────────────

	/**
	 * Route a matrix-vector multiply through Q4_K / FP16 / FP32 resident, else CPU.
	 */
	private float[] matVecProjection(GgufReader.QuantizedTensor quant,
			DeviceQ4KMatrix[] q4, DeviceHalfMatrix[] half, DeviceFloatMatrix[] fp32,
			int li, float[] x, int rows, int cols) {
		try {
			if (q4 != null && q4[li] != null)
				return backend.sgemv(q4[li], x);
			if (half != null && half[li] != null)
				return backend.sgemv(half[li], x);
			if (fp32 != null && fp32[li] != null)
				return backend.sgemv(fp32[li], x);
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
		}
		return matVec(quant, x, rows, cols);
	}

	/**
	 * {@link #matVecProjection} into {@code out[0, rows)}: the same backend choice, and on
	 * the CPU path no allocation. Returns {@code out}.
	 */
	private float[] matVecProjectionInto(GgufReader.QuantizedTensor quant,
			DeviceQ4KMatrix[] q4, DeviceHalfMatrix[] half, DeviceFloatMatrix[] fp32,
			int li, float[] x, float[] out, int rows, int cols) {
		try {
			if (q4 != null && q4[li] != null) {
				backend.sgemvInto(q4[li], x, out);
				return out;
			}
			if (half != null && half[li] != null) {
				backend.sgemvInto(half[li], x, out);
				return out;
			}
			if (fp32 != null && fp32[li] != null) {
				backend.sgemvInto(fp32[li], x, out);
				return out;
			}
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
		}
		matVecEventInto(quant, x, out, rows, cols);
		return out;
	}

	/** Row-range {@link #matVecEventInto}: rows {@code [rowStart, rowEnd)} into {@code out[0, rowEnd - rowStart)}. */
	static void matVecEventInto(GgufReader.QuantizedTensor A, float[] x, float[] out, int rowStart, int rowEnd,
			int cols) {
		MatVecEvent evt = new MatVecEvent();
		evt.begin();
		try {
			matVecInto(A, x, out, rowStart, rowEnd, cols);
			evt.backend(matVecQuantBackend(A.type()));
			evt.rows = rowEnd - rowStart;
			evt.cols = cols;
		} finally {
			evt.commit();
		}
	}

	/** {@link #matVec(GgufReader.QuantizedTensor, float[], int, int)} into {@code out[0, rows)}, with its JFR event. */
	static void matVecEventInto(GgufReader.QuantizedTensor A, float[] x, float[] out, int rows, int cols) {
		MatVecEvent evt = new MatVecEvent();
		evt.begin();
		try {
			matVecInto(A, x, out, rows, cols);
			evt.backend(matVecQuantBackend(A.type()));
			evt.rows = rows;
			evt.cols = cols;
		} finally {
			evt.commit();
		}
	}

	/**
	 * Shared-activation projections (Q/K/V or gate/up): one device upload of {@code x}
	 * when every slot is the same resident backend. Returns {@code null} to fall back
	 * to per-matrix {@link #matVecProjection}.
	 */
	private float[][] matVecProjectionSameX(
			GgufReader.QuantizedTensor qa, GgufReader.QuantizedTensor qb, GgufReader.QuantizedTensor qc,
			DeviceQ4KMatrix[] q4a, DeviceQ4KMatrix[] q4b, DeviceQ4KMatrix[] q4c,
			DeviceHalfMatrix[] ha, DeviceHalfMatrix[] hb, DeviceHalfMatrix[] hc,
			DeviceFloatMatrix[] fa, DeviceFloatMatrix[] fb, DeviceFloatMatrix[] fc,
			int li, float[] x) {
		try {
			return sameXOnDevice(qc, q4a, q4b, q4c, ha, hb, hc, fa, fb, fc, li, x);
		} catch (IllegalStateException ex) {
			matVecFallback.absorb(ex);
			return null;
		}
	}

	private float[][] sameXOnDevice(GgufReader.QuantizedTensor qc,
			DeviceQ4KMatrix[] q4a, DeviceQ4KMatrix[] q4b, DeviceQ4KMatrix[] q4c,
			DeviceHalfMatrix[] ha, DeviceHalfMatrix[] hb, DeviceHalfMatrix[] hc,
			DeviceFloatMatrix[] fa, DeviceFloatMatrix[] fb, DeviceFloatMatrix[] fc,
			int li, float[] x) {
		boolean trio = qc != null || (q4c != null) || (hc != null) || (fc != null);
		if (q4a != null && q4a[li] != null && q4b != null && q4b[li] != null
				&& (!trio || (q4c != null && q4c[li] != null))) {
			if (trio)
				return backend.sgemvSameX(new DeviceQ4KMatrix[] { q4a[li], q4b[li], q4c[li] }, x);
			return backend.sgemvSameX(new DeviceQ4KMatrix[] { q4a[li], q4b[li] }, x);
		}
		if (ha != null && ha[li] != null && hb != null && hb[li] != null
				&& (!trio || (hc != null && hc[li] != null))) {
			if (trio)
				return backend.sgemvSameX(new DeviceHalfMatrix[] { ha[li], hb[li], hc[li] }, x);
			return backend.sgemvSameX(new DeviceHalfMatrix[] { ha[li], hb[li] }, x);
		}
		if (fa != null && fa[li] != null && fb != null && fb[li] != null
				&& (!trio || (fc != null && fc[li] != null))) {
			if (trio)
				return backend.sgemvSameX(new DeviceFloatMatrix[] { fa[li], fb[li], fc[li] }, x);
			return backend.sgemvSameX(new DeviceFloatMatrix[] { fa[li], fb[li] }, x);
		}
		return null;
	}

	/**
	 * Route a matrix-vector multiply through the correct backend (FP16 resident path).
	 *
	 * When {@code dev} is non-null the call goes through
	 * {@link MatVec#sgemv(DeviceHalfMatrix, float[])} — no H2D transfer per call.
	 * When null, falls through to the quantized CPU matVec.
	 */
	private float[] matVecLayer(GgufReader.QuantizedTensor quant, DeviceHalfMatrix dev,
			float[] x, int rows, int cols) {
		if (dev != null) {
			try {
				return backend.sgemv(dev, x);
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		return matVec(quant, x, rows, cols);
	}

	/**
	 * Zero-allocation matrix-vector multiply into a caller-provided buffer.
	 * Q4_K, Q5_K, Q6_K and Q8_0 take the integer-dot kernels
	 * ({@link CpuIntegerKernels}) unless they are switched off; otherwise fast
	 * paths for Q4_K (type 12) and Q8_0 (type 8) — no heap allocation.
	 * Allocate-and-copy fallback for other quantisation types.
	 *
	 * <p>Used by {@link #sgemmLayerInto} to eliminate per-matVec allocation in
	 * the CPU quantized batched-prefill path.
	 */
	static void matVecInto(GgufReader.QuantizedTensor A, float[] x, float[] out, int rows, int cols) {
		if (CpuKernelSelection.integerMatVec(A.type())) {
			CpuIntegerKernels.matVecInto(A, x, 0, rows, out, cols);
			return;
		}
		switch (A.type()) {
		case 12 -> matVecQ4KrawInto(A.data(), x, 0, rows, out, cols);
		case 8  -> matVecQ8_0rawInto(A.data(), x, 0, rows, out, cols);
		default -> {
			float[] tmp = matVec(A, x, rows, cols);
			System.arraycopy(tmp, 0, out, 0, rows);
		}
		}
	}

	/** Row-range variant of {@link #matVecInto} — used by Phi3 fused-tensor paths. */
	static void matVecInto(GgufReader.QuantizedTensor A, float[] x, float[] out,
			int rowStart, int rowEnd, int cols) {
		if (CpuKernelSelection.integerMatVec(A.type())) {
			CpuIntegerKernels.matVecInto(A, x, rowStart, rowEnd, out, cols);
			return;
		}
		switch (A.type()) {
		case 12 -> matVecQ4KrawInto(A.data(), x, rowStart, rowEnd, out, cols);
		case 8  -> matVecQ8_0rawInto(A.data(), x, rowStart, rowEnd, out, cols);
		default -> {
			float[] tmp = matVecQuantizedNoEvent(A, x, rowStart, rowEnd, cols);
			System.arraycopy(tmp, 0, out, 0, rowEnd - rowStart);
		}
		}
	}

	/**
	 * Route a matrix-vector multiply through the correct backend (FP32 resident path).
	 *
	 * Used when the backend does not support FP16 resident GEMV (e.g. ROCm on gfx1010).
	 * When {@code dev} is non-null the call goes through
	 * {@link MatVec#sgemv(DeviceFloatMatrix, float[])} — no H2D transfer per call.
	 * When null, falls through to the quantized CPU matVec.
	 */
	private float[] matVecLayer(GgufReader.QuantizedTensor quant, DeviceFloatMatrix dev,
			float[] x, int rows, int cols) {
		if (dev != null) {
			try {
				return backend.sgemv(dev, x);
			} catch (IllegalStateException ex) {
				matVecFallback.absorb(ex);
			}
		}
		return matVec(quant, x, rows, cols);
	}

	/**
	 * Dequantize a {@link GgufReader.QuantizedTensor} to a flat float[] array.
	 *
	 * <p>Used once per weight matrix at load time when {@link CudaMatVec} is the
	 * backend. The returned array is immediately uploaded via
	 * {@link CudaMatVec#uploadHalf} and then eligible for GC — it is never kept alive.
	 *
	 * @param t    quantized weight tensor
	 * @param rows number of rows
	 * @param cols number of columns
	 * @return row-major float[rows * cols] with all values dequantized
	 */
	static float[] dequantize(GgufReader.QuantizedTensor t, int rows, int cols) {
		long start = DeviceStaging.hostDequantStart();
		float[] out = dequantizeByType(t, rows, cols);
		DeviceStaging.hostDequantDone(start, t.type());
		return out;
	}

	private static float[] dequantizeByType(GgufReader.QuantizedTensor t, int rows, int cols) {
		return switch (t.type()) {
		case 0  -> dequantizeF32(t.bytes(), rows, cols);
		case 1  -> dequantizeF16(t.bytes(), rows, cols);
		case 2, 3, 6, 7 -> GgufLegacyQuantCodec.decode(t.data(), t.type(), (long) rows * cols);
		case 8  -> dequantizeQ8_0(t.bytes(), rows, cols);
		case 10 -> dequantizeQ2K(t.bytes(), rows, cols);
		case 11 -> dequantizeQ3K(t.bytes(), rows, cols);
		case 12 -> GgufKQuantCodec.decodeQ4KRows(t.bytes(), rows, cols);
		case 13 -> GgufKQuantCodec.decodeQ5KRows(t.bytes(), rows, cols);
		case 14 -> GgufKQuantCodec.decodeQ6KRows(t.bytes(), rows, cols);
		case 16, 17, 18, 19, 20, 21, 22, 23, 29 -> GgufIqQuantCodec.decode(t.data(), t.type(), (long) rows * cols);
		default -> throw new UnsupportedOperationException(
				"dequantize not implemented for GGUF tensor type " + t.type());
		};
	}

	private static float[] dequantizeF32(byte[] raw, int rows, int cols) {
		int n = rows * cols;
		float[] out = new float[n];
		java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN);
		for (int i = 0; i < n; i++) out[i] = bb.getFloat(i * 4);
		return out;
	}

	/** GGUF tensor type 1 (F16): plain 2-byte half-floats, no block scaling. */
	private static float[] dequantizeF16(byte[] raw, int rows, int cols) {
		int n = rows * cols;
		float[] out = new float[n];
		java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN);
		for (int i = 0; i < n; i++) out[i] = GgufReader.f16ToF32(bb.getShort(i * 2));
		return out;
	}

	private static float[] dequantizeQ8_0(byte[] raw, int rows, int cols) {
		final int BLOCK_SIZE = 32;
		final int BLOCK_BYTES = 34;
		int n = rows * cols;
		float[] out = new float[n];
		int blocksPerRow = cols / BLOCK_SIZE;
		int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		for (int r = 0; r < rows; r++) {
			int rowOff = r * bytesPerRow;
			for (int b = 0; b < blocksPerRow; b++) {
				int bo = rowOff + b * BLOCK_BYTES;
				float scale = GgufReader.f16ToF32(readLE16(raw, bo));
				int outBase = r * cols + b * BLOCK_SIZE;
				for (int i = 0; i < BLOCK_SIZE; i++)
					out[outBase + i] = scale * raw[bo + 2 + i];
			}
		}
		return out;
	}

	// Q2_K: [scales:16][qs:64][d:f16][dmin:f16] = 84 bytes per 256 elements
	private static float[] dequantizeQ2K(byte[] raw, int rows, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 84;
		float[] out = new float[rows * cols];
		int blocksPerRow = cols / BLOCK_SIZE;
		int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		for (int r = 0; r < rows; r++) {
			int rowByteOff = r * bytesPerRow;
			int outBase    = r * cols;
			for (int b = 0; b < blocksPerRow; b++) {
				int bo     = rowByteOff + b * BLOCK_BYTES;
				int scBase = bo;       // 16 scale bytes
				int qsBase = bo + 16;  // 64 qs bytes
				float d    = GgufReader.f16ToF32(readLE16(raw, bo + 80));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 82));
				int oi = outBase + b * BLOCK_SIZE;
				for (int half = 0; half < 2; half++) {
					int sh = scBase + half * 8;
					int qh = qsBase + half * 32;
					for (int l = 0; l < 16; l++) {
						int q0 = raw[qh + l]      & 0xFF;
						int q1 = raw[qh + l + 16] & 0xFF;
						out[oi + l +   0] = d * (raw[sh+0] & 0xF) * ( q0       & 3) - dmin * ((raw[sh+0] & 0xFF) >> 4);
						out[oi + l +  16] = d * (raw[sh+1] & 0xF) * ( q1       & 3) - dmin * ((raw[sh+1] & 0xFF) >> 4);
						out[oi + l +  32] = d * (raw[sh+2] & 0xF) * ((q0 >> 2) & 3) - dmin * ((raw[sh+2] & 0xFF) >> 4);
						out[oi + l +  48] = d * (raw[sh+3] & 0xF) * ((q1 >> 2) & 3) - dmin * ((raw[sh+3] & 0xFF) >> 4);
						out[oi + l +  64] = d * (raw[sh+4] & 0xF) * ((q0 >> 4) & 3) - dmin * ((raw[sh+4] & 0xFF) >> 4);
						out[oi + l +  80] = d * (raw[sh+5] & 0xF) * ((q1 >> 4) & 3) - dmin * ((raw[sh+5] & 0xFF) >> 4);
						out[oi + l +  96] = d * (raw[sh+6] & 0xF) * ((q0 >> 6) & 3) - dmin * ((raw[sh+6] & 0xFF) >> 4);
						out[oi + l + 112] = d * (raw[sh+7] & 0xF) * ((q1 >> 6) & 3) - dmin * ((raw[sh+7] & 0xFF) >> 4);
					}
					oi += 128;
				}
			}
		}
		return out;
	}

	// Q3_K: [hmask:32][qs:64][scales:12][d:f16] = 110 bytes per 256 elements
	private static float[] dequantizeQ3K(byte[] raw, int rows, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 110;
		float[] out = new float[rows * cols];
		int blocksPerRow = cols / BLOCK_SIZE;
		int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		int[] sc = new int[16];
		for (int r = 0; r < rows; r++) {
			int rowByteOff = r * bytesPerRow;
			int outBase    = r * cols;
			for (int b = 0; b < blocksPerRow; b++) {
				int bo     = rowByteOff + b * BLOCK_BYTES;
				int hmBase = bo;        // 32 hmask bytes
				int qsBase = bo + 32;   // 64 qs bytes
				int scBase = bo + 96;   // 12 scale bytes
				float d = GgufReader.f16ToF32(readLE16(raw, bo + 108));

				// Unpack 16 × 6-bit signed scales from 12 bytes
				int aux0 = (raw[scBase+ 0]&0xFF)|((raw[scBase+ 1]&0xFF)<<8)|((raw[scBase+ 2]&0xFF)<<16)|((raw[scBase+ 3]&0xFF)<<24);
				int aux1 = (raw[scBase+ 4]&0xFF)|((raw[scBase+ 5]&0xFF)<<8)|((raw[scBase+ 6]&0xFF)<<16)|((raw[scBase+ 7]&0xFF)<<24);
				int aux2 = (raw[scBase+ 8]&0xFF)|((raw[scBase+ 9]&0xFF)<<8)|((raw[scBase+10]&0xFF)<<16)|((raw[scBase+11]&0xFF)<<24);
				int[] utmp = {
					( aux0        & 0x0f0f0f0f) | (((aux2      ) & 0x03030303) << 4),
					( aux1        & 0x0f0f0f0f) | (((aux2 >>> 2) & 0x03030303) << 4),
					((aux0 >>> 4) & 0x0f0f0f0f) | (((aux2 >>> 4) & 0x03030303) << 4),
					((aux1 >>> 4) & 0x0f0f0f0f) | (((aux2 >>> 6) & 0x03030303) << 4),
				};
				for (int k = 0; k < 4; k++) {
					sc[k*4+0] = ( utmp[k]        & 0xFF) - 32;
					sc[k*4+1] = ((utmp[k] >>>  8) & 0xFF) - 32;
					sc[k*4+2] = ((utmp[k] >>> 16) & 0xFF) - 32;
					sc[k*4+3] = ((utmp[k] >>> 24) & 0xFF) - 32;
				}

				int is  = 0;
				int m   = 1;
				int oi  = outBase + b * BLOCK_SIZE;
				for (int half = 0; half < 2; half++) {
					int qh    = qsBase + half * 32;
					int shift = 0;
					for (int j = 0; j < 4; j++) {
						float dl0 = d * sc[is++];
						for (int l = 0; l < 16; l++) {
							int low2 = (raw[qh + l]      & 0xFF) >>> shift & 3;
							int hi   = ((raw[hmBase + l]      & 0xFF) & m) != 0 ? 4 : 0;
							out[oi++] = dl0 * (float) ((low2 | hi) - 4);
						}
						float dl1 = d * sc[is++];
						for (int l = 0; l < 16; l++) {
							int low2 = (raw[qh + l + 16] & 0xFF) >>> shift & 3;
							int hi   = ((raw[hmBase + l + 16] & 0xFF) & m) != 0 ? 4 : 0;
							out[oi++] = dl1 * (float) ((low2 | hi) - 4);
						}
						shift += 2;
						m <<= 1;
					}
				}
			}
		}
		return out;
	}

	/**
	 * Matrix–vector multiply: y[rows] = A[rows, cols] × x[cols] A is stored
	 * row-major: A[r, c] = weights[r * cols + c]
	 *
	 * Implementation: for large matrices (rows ≥ 256) the outer loop runs in
	 * parallel on the {@code --threads} worker pool via {@link CpuThreads#forEach}.
	 * This spreads the dominant matmul operations (Q/K/V projection, FFN
	 * gate/up/down, output projection) across the configured CPU threads.
	 *
	 * For small matrices the parallel overhead exceeds the gain; a plain loop is
	 * used below the threshold.
	 *
	 * Thread-safety: reads A and x (immutable during the call), writes to
	 * independent rows of y — no shared mutable state.
	 */
	static float[] matVec(float[] A, float[] x, int rows, int cols) {
		float[] y = new float[rows];
		matVecInto(A, x, y, rows, cols);
		return y;
	}

	/** {@link #matVec(float[], float[], int, int)} into {@code y[0, rows)}, no allocation. */
	static void matVecInto(float[] A, float[] x, float[] y, int rows, int cols) {
		if (rows >= 256) {
			CpuThreads.forEach(rows, r -> {
				float acc = 0f;
				int base = r * cols;
				for (int c = 0; c < cols; c++)
					acc += A[base + c] * x[c];
				y[r] = acc;
			});
		} else {
			for (int r = 0; r < rows; r++) {
				float acc = 0f;
				int base = r * cols;
				for (int c = 0; c < cols; c++)
					acc += A[base + c] * x[c];
				y[r] = acc;
			}
		}
	}

	// ── Quantized matVec overloads ────────────────────────────────────────────

	/**
	 * Matrix–vector multiply against a raw quantised weight tensor.
	 *
	 * <p>
	 * <b>Replaces the float[] overload for large projection matrices in
	 * Phi3TransformerHandler.</b> Dequantisation happens one block at a time inside
	 * the inner loop; the maximum live float allocation is one 256-element block
	 * (~1 kB), not the full weight tensor (~10–100 MB for large models).
	 *
	 * <p>
	 * Supports type IDs:
	 * <ul>
	 * <li>0 (F32) — byte-reinterpret, same precision as the float[] overload
	 * <li>12 (Q4_K) — block-wise dequantisation, the format used by Q4_K_M models
	 * <li>8 (Q8_0) — block-wise dequantisation
	 * </ul>
	 *
	 * @param A        quantised weight tensor (row-major, shape [totalRows, cols])
	 * @param x        input vector of length {@code cols}
	 * @param rowStart first row to include (inclusive)
	 * @param rowEnd   last row to include (exclusive)
	 * @param cols     number of columns (= length of x)
	 * @return y[rowEnd - rowStart] result vector
	 */
	static float[] matVec(GgufReader.QuantizedTensor A, float[] x, int rowStart, int rowEnd, int cols) {
		MatVecEvent evt = new MatVecEvent();
		evt.begin();
		try {
			float[] y = matVecQuantizedNoEvent(A, x, rowStart, rowEnd, cols);
			evt.backend(matVecQuantBackend(A.type()));
			evt.rows = rowEnd - rowStart;
			evt.cols = cols;
			return y;
		} finally {
			evt.commit();
		}
	}

	/**
	 * Returns the JFR backend for a quantized matVec call.
	 *
	 * <p>All quantized overloads (matVecQ4Kraw, matVecQ6Kraw, etc.)
	 * are pure-Java CPU computations executed on
	 * the {@code --threads} worker pool. They never touch a GPU, so they are labelled
	 * {@link MatVecBackend#CPU} — the same label used by {@link CpuMatVec#sgemv}.
	 * This ensures juno.MatVec.backend.cpu.count reflects the true number of
	 * CPU-side matrix multiplies, including quantized ones.
	 *
	 * @param ggmlType GGUF tensor type ID (unused — kept for signature clarity)
	 */
	@SuppressWarnings("unused")
	private static MatVecBackend matVecQuantBackend(int ggmlType) {
		return MatVecBackend.CPU;
	}

	/** Quantized matVec without JFR (inner implementation for {@link #matVec(GgufReader.QuantizedTensor, float[], int, int, int)}). */
	private static float[] matVecQuantizedNoEvent(GgufReader.QuantizedTensor A, float[] x, int rowStart, int rowEnd,
			int cols) {
		if (CpuKernelSelection.integerMatVec(A.type())) {
			float[] y = new float[rowEnd - rowStart];
			CpuIntegerKernels.matVecInto(A, x, rowStart, rowEnd, y, cols);
			return y;
		}
		return matVecFloatActivation(A, x, rowStart, rowEnd, cols);
	}

	/**
	 * Quantized matVec over the float activation, never the integer-dot kernels.
	 * For callers whose result must be exactly differentiable by a float backward
	 * pass (LoRA training), and for comparisons against the integer kernels.
	 */
	static float[] matVecFloatActivation(GgufReader.QuantizedTensor A, float[] x, int rowStart, int rowEnd,
			int cols) {
		return switch (A.type()) {
		case 0  -> ActivationCodec.matVecF32raw(A.data(), x, rowStart, rowEnd, cols);
		case 1  -> matVecF16raw(A.data(), x, rowStart, rowEnd, cols);
		case 2, 3, 6, 7 -> GgufLegacyQuantCodec.matVec(A.data(), A.type(), x, rowStart, rowEnd, cols);
		case 8  -> matVecQ8_0raw(A.data(), x, rowStart, rowEnd, cols);
		case 10 -> matVecQ2Kraw(A.data(), x, rowStart, rowEnd, cols);
		case 11 -> matVecQ3Kraw(A.data(), x, rowStart, rowEnd, cols);
		case 12 -> matVecQ4Kraw(A.data(), x, rowStart, rowEnd, cols);
		case 13 -> matVecQ5Kraw(A.data(), x, rowStart, rowEnd, cols);
		case 14 -> matVecQ6Kraw(A.data(), x, rowStart, rowEnd, cols);
		case 16, 17, 18, 19, 20, 21, 22, 23, 29 -> GgufIqQuantCodec.matVec(A.data(), A.type(), x, rowStart, rowEnd, cols);
		default -> throw new UnsupportedOperationException("Quantized matVec not implemented for GGUF tensor type " + A.type()
				+ " — add a case branch or convert to float[] first.");
		};
	}

	/**
	 * Quantized matVec for the full tensor (all rows).
	 *
	 * @param rows must equal {@code A.nelems() / cols}
	 */
	static float[] matVec(GgufReader.QuantizedTensor A, float[] x, int rows, int cols) {
		return matVec(A, x, 0, rows, cols);
	}

	// ── F32 raw bytes matVec ──────────────────────────────────────────────────

	private static float[] matVecF32raw(byte[] raw, float[] x, int rowStart, int rowEnd, int cols) {
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];
		// Read floats directly from the raw byte array using bit manipulation.
		// Avoids allocating a ByteBuffer wrapper per row inside the parallel lambda
		// (which caused 2048+ heap allocations per matVec call on large weight shapes).
		CpuThreads.forEach(rows, r -> {
			float acc = 0f;
			int base = ((rowStart + r) * cols) * 4;
			for (int c = 0; c < cols; c++, base += 4) {
				int bits = (raw[base]     & 0xFF)
						| ((raw[base + 1] & 0xFF) << 8)
						| ((raw[base + 2] & 0xFF) << 16)
						| ((raw[base + 3] & 0xFF) << 24);
				acc += Float.intBitsToFloat(bits) * x[c];
			}
			y[r] = acc;
		});
		return y;
	}

	/**
	 * GGUF tensor type 1 (F16) raw-bytes matVec. F16 is a plain, unquantized 2-byte
	 * half-float per element — no block scaling, unlike the Q*_K/Q8_0 types
	 * below. GGUF tensor bytes are always little-endian regardless of the
	 * cluster's {@code --byteOrder} activation-wire setting (that flag only
	 * governs inter-node activation serialization, never model weight bytes),
	 * so the byte assembly here is fixed little-endian, matching
	 * {@link #matVecF32raw} and every other raw matVec in this file.
	 *
	 * <p>Uses the same {@link GgufReader#f16ToF32} conversion as
	 * {@code GgufReader.loadF16} so a weight kept in raw/quantized form here
	 * produces bit-identical results to one eagerly dequantized via
	 * {@code GgufReader.tensor()}.
	 */
	private static float[] matVecF16raw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];
		CpuThreads.forEach(rows, r -> {
			float acc = 0f;
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * cols * 2, cols * 2);
			int base = 0;
			for (int c = 0; c < cols; c++, base += 2) {
				short bits = (short) ((raw[base] & 0xFF) | ((raw[base + 1] & 0xFF) << 8));
				acc += GgufReader.f16ToF32(bits) * x[c];
			}
			y[r] = acc;
		});
		return y;
	}

	// ── Q4_K raw bytes matVec ─────────────────────────────────────────────────

	/**
	 * Q4_K block-wise matrix–vector multiply.
	 *
	 * Block layout: [d:f16(2)][dmin:f16(2)][sc:12][qs:128] = 144 bytes per 256
	 * elements. 4 groups of 64 elements; each group yields two 32-element
	 * sub-blocks via low/high nibbles of the same qs bytes — matching the reference implementation
	 * dequantize_row_q4_K.
	 *
	 * No per-row heap allocations: sc and qs data are read directly from raw[]
	 * using offset arithmetic, eliminating the byte[] copies that would otherwise
	 * produce ~140 B × rows of GC pressure per call.
	 */
	// ── Q2_K raw bytes matVec ─────────────────────────────────────────────────

	/**
	 * Q2_K block-wise matrix–vector multiply.
	 *
	 * Block layout: [scales:16][qs:64][d:f16][dmin:f16] = 84 bytes per 256 elements.
	 * Two halves of 128 elements; 8 scale bytes per half encode a 4-bit scale
	 * (lower nibble) and 4-bit min (upper nibble). 2-bit quants packed 4 per byte.
	 * Mirrors the reference dequantize_row_q2_K.
	 */
	private static float[] matVecQ2Kraw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 84; // 16 + 64 + 2 + 2
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];

		CpuThreads.forEach(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int xBase = 0;

			for (int b = 0; b < blocksPerRow; b++) {
				int bo     = rowByteOffset + b * BLOCK_BYTES;
				int scBase = bo;       // 16 scale bytes
				int qsBase = bo + 16;  // 64 qs bytes
				float d    = GgufReader.f16ToF32(readLE16(raw, bo + 80));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 82));

				// Two halves of 128 elements each
				for (int half = 0; half < 2; half++) {
					int sh = scBase + half * 8;
					int qh = qsBase + half * 32;

					for (int l = 0; l < 16; l++) {
						int q0 = raw[qh + l]      & 0xFF;
						int q1 = raw[qh + l + 16] & 0xFF;
						acc += (d * (raw[sh + 0] & 0xF) * ( q0       & 3) - dmin * ((raw[sh + 0] & 0xFF) >> 4)) * x[xBase + l +   0];
						acc += (d * (raw[sh + 1] & 0xF) * ( q1       & 3) - dmin * ((raw[sh + 1] & 0xFF) >> 4)) * x[xBase + l +  16];
						acc += (d * (raw[sh + 2] & 0xF) * ((q0 >> 2) & 3) - dmin * ((raw[sh + 2] & 0xFF) >> 4)) * x[xBase + l +  32];
						acc += (d * (raw[sh + 3] & 0xF) * ((q1 >> 2) & 3) - dmin * ((raw[sh + 3] & 0xFF) >> 4)) * x[xBase + l +  48];
						acc += (d * (raw[sh + 4] & 0xF) * ((q0 >> 4) & 3) - dmin * ((raw[sh + 4] & 0xFF) >> 4)) * x[xBase + l +  64];
						acc += (d * (raw[sh + 5] & 0xF) * ((q1 >> 4) & 3) - dmin * ((raw[sh + 5] & 0xFF) >> 4)) * x[xBase + l +  80];
						acc += (d * (raw[sh + 6] & 0xF) * ((q0 >> 6) & 3) - dmin * ((raw[sh + 6] & 0xFF) >> 4)) * x[xBase + l +  96];
						acc += (d * (raw[sh + 7] & 0xF) * ((q1 >> 6) & 3) - dmin * ((raw[sh + 7] & 0xFF) >> 4)) * x[xBase + l + 112];
					}
					xBase += 128;
				}
			}
			y[r] = acc;
		});
		return y;
	}

	// ── Q3_K raw bytes matVec ─────────────────────────────────────────────────

	/**
	 * Q3_K block-wise matrix–vector multiply.
	 *
	 * Block layout: [hmask:32][qs:64][scales:12][d:f16] = 110 bytes per 256 elements.
	 * 3-bit quants: 2 low bits from qs, 1 high bit from hmask. 16 groups of 16
	 * elements, each with a signed 6-bit scale (stored biased +32).
	 * Mirrors the reference dequantize_row_q3_K.
	 */
	private static float[] matVecQ3Kraw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE  = 256;
		final int BLOCK_BYTES = 110; // 32 + 64 + 12 + 2
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow  = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];

		CpuThreads.forEach(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int   xBase = 0;
			int[] sc = new int[16];

			for (int b = 0; b < blocksPerRow; b++) {
				int bo      = rowByteOffset + b * BLOCK_BYTES;
				int hmBase  = bo;       // 32 hmask bytes
				int qsBase  = bo + 32;  // 64 qs bytes
				int scBase  = bo + 96;  // 12 scale bytes
				float d = GgufReader.f16ToF32(readLE16(raw, bo + 108));

				// Unpack 16 × 6-bit signed scales from 12 bytes — mirrors the reference kmask logic
				int aux0 = (raw[scBase+ 0]&0xFF)|((raw[scBase+ 1]&0xFF)<<8)|((raw[scBase+ 2]&0xFF)<<16)|((raw[scBase+ 3]&0xFF)<<24);
				int aux1 = (raw[scBase+ 4]&0xFF)|((raw[scBase+ 5]&0xFF)<<8)|((raw[scBase+ 6]&0xFF)<<16)|((raw[scBase+ 7]&0xFF)<<24);
				int aux2 = (raw[scBase+ 8]&0xFF)|((raw[scBase+ 9]&0xFF)<<8)|((raw[scBase+10]&0xFF)<<16)|((raw[scBase+11]&0xFF)<<24);
				int[] utmp = {
					( aux0        & 0x0f0f0f0f) | (((aux2      ) & 0x03030303) << 4),
					( aux1        & 0x0f0f0f0f) | (((aux2 >>> 2) & 0x03030303) << 4),
					((aux0 >>> 4) & 0x0f0f0f0f) | (((aux2 >>> 4) & 0x03030303) << 4),
					((aux1 >>> 4) & 0x0f0f0f0f) | (((aux2 >>> 6) & 0x03030303) << 4),
				};
				for (int k = 0; k < 4; k++) {
					sc[k*4+0] = ( utmp[k]        & 0xFF) - 32;
					sc[k*4+1] = ((utmp[k] >>>  8) & 0xFF) - 32;
					sc[k*4+2] = ((utmp[k] >>> 16) & 0xFF) - 32;
					sc[k*4+3] = ((utmp[k] >>> 24) & 0xFF) - 32;
				}

				// hmask[0..15] carries the high bit for dl0 elements across both halves;
				// hmask[16..31] does the same for dl1 elements. m advances as a bitmask.
				int is    = 0;
				int m     = 1;
				for (int half = 0; half < 2; half++) {
					int qh    = qsBase + half * 32;
					int shift = 0;
					for (int j = 0; j < 4; j++) {
						float dl0 = d * sc[is++];
						for (int l = 0; l < 16; l++) {
							int low2 = (raw[qh + l]      & 0xFF) >>> shift & 3;
							int hi   = ((raw[hmBase + l]      & 0xFF) & m) != 0 ? 4 : 0;
							acc += dl0 * (float) ((low2 | hi) - 4) * x[xBase++];
						}
						float dl1 = d * sc[is++];
						for (int l = 0; l < 16; l++) {
							int low2 = (raw[qh + l + 16]  & 0xFF) >>> shift & 3;
							int hi   = ((raw[hmBase + l + 16] & 0xFF) & m) != 0 ? 4 : 0;
							acc += dl1 * (float) ((low2 | hi) - 4) * x[xBase++];
						}
						shift += 2;
						m <<= 1;
					}
				}
			}
			y[r] = acc;
		});
		return y;
	}

	// ── Q4_K raw bytes matVec ─────────────────────────────────────────────────

	private static float[] matVecQ4Kraw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE = 256;
		final int BLOCK_BYTES = 144;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];
		matVecQ4KrawInto(weights, x, rowStart, rowEnd, y, cols);
		return y;
	}

	/**
	 * Zero-allocation Q4_K matVec: writes into caller-provided {@code y[0..rows)}.
	 * Same inner loop as {@link #matVecQ4Kraw} — same numerical result, no heap
	 * allocation.
	 */
	private static void matVecQ4KrawInto(MemorySegment weights, float[] x, int rowStart, int rowEnd,
			float[] y, int cols) {
		final int BLOCK_SIZE = 256;
		final int BLOCK_BYTES = 144;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;

		CpuThreads.forEach(rowEnd - rowStart, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int xBase = 0;

			for (int b = 0; b < blocksPerRow; b++) {
				int bo     = rowByteOffset + b * BLOCK_BYTES;
				int scBase = bo + 4;
				int qsBase = bo + 16;
				float d    = GgufReader.f16ToF32(readLE16(raw, bo));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 2));

				int qi = 0;
				for (int g = 0; g < BLOCK_SIZE; g += 64) {
					int s0 = g / 32;
					int s1 = s0 + 1;
					float scale0 = d * q4kScaleRaw(raw, scBase, s0);
					float min0   = dmin * q4kMinRaw(raw, scBase, s0);
					float scale1 = d * q4kScaleRaw(raw, scBase, s1);
					float min1   = dmin * q4kMinRaw(raw, scBase, s1);

					for (int i = 0; i < 32; i++)
						acc += (scale0 * (raw[qsBase + qi + i] & 0x0F) - min0) * x[xBase + g + i];
					for (int i = 0; i < 32; i++)
						acc += (scale1 * ((raw[qsBase + qi + i] >> 4) & 0x0F) - min1)
								* x[xBase + g + 32 + i];
					qi += 32;
				}
				xBase += BLOCK_SIZE;
			}
			y[r] = acc;
		});
	}

	/** Q4_K scale[j]: reads 6-bit packed value directly from raw[] at scBase. */
	static float q4kScaleRaw(byte[] raw, int scBase, int j) {
		int v = (j < 4) ? raw[scBase + j] & 0x3F
				: ((raw[scBase + j + 4] & 0x0F) | ((raw[scBase + j - 4] & 0xC0) >> 2)) & 0x3F;
		return v;
	}

	/** Q4_K min[j]: reads 6-bit packed value directly from raw[] at scBase. */
	static float q4kMinRaw(byte[] raw, int scBase, int j) {
		int v = (j < 4) ? raw[scBase + j + 4] & 0x3F
				: (((raw[scBase + j + 4] & 0xFF) >> 4) | ((raw[scBase + j] & 0xC0) >> 2)) & 0x3F;
		return v;
	}

	// ── Q8_0 raw bytes matVec ─────────────────────────────────────────────────

	private static float[] matVecQ8_0raw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE = 32;
		final int BLOCK_BYTES = 34; // 2 (f16 scale) + 32 (int8)
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];
		matVecQ8_0rawInto(weights, x, rowStart, rowEnd, y, cols);
		return y;
	}

	/** Zero-allocation Q8_0 matVec: writes into {@code y[0..rows)}. */
	private static void matVecQ8_0rawInto(MemorySegment weights, float[] x, int rowStart, int rowEnd,
			float[] y, int cols) {
		final int BLOCK_SIZE = 32;
		final int BLOCK_BYTES = 34;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;

		CpuThreads.forEach(rowEnd - rowStart, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int xBase = 0;
			for (int b = 0; b < blocksPerRow; b++) {
				int bo = rowByteOffset + b * BLOCK_BYTES;
				float scale = GgufReader.f16ToF32(readLE16(raw, bo));
				for (int i = 0; i < BLOCK_SIZE; i++)
					acc += scale * raw[bo + 2 + i] * x[xBase + i];
				xBase += BLOCK_SIZE;
			}
			y[r] = acc;
		});
	}

	/** Read a little-endian signed 16-bit value from raw bytes at offset. */
	static short readLE16(byte[] raw, int offset) {
		return (short) ((raw[offset] & 0xFF) | ((raw[offset + 1] & 0xFF) << 8));
	}

	// ── Q5_K raw bytes matVec ─────────────────────────────────────────────────

	/**
	 * Q5_K block-wise matrix–vector multiply.
	 *
	 * Block layout: [d:f16(2)][dmin:f16(2)][sc:12][qh:32][qs:128] = 176 bytes per
	 * 256 elements. 5th bit per element stored in qh: value = (nibble | (qh_bit <<
	 * 4)).
	 *
	 * No per-row heap allocations: sc, qh, qs are read directly from raw[].
	 */
	private static float[] matVecQ5Kraw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE = 256;
		final int BLOCK_BYTES = 176;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];

		CpuThreads.forEach(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int xBase = 0;

			for (int b = 0; b < blocksPerRow; b++) {
				int bo = rowByteOffset + b * BLOCK_BYTES;
				int scBase = bo + 4; // 12 scale bytes [bo+4, bo+15]
				int qhBase = bo + 16; // 32 hi-bit bytes [bo+16, bo+47]
				int qsBase = bo + 48; // 128 nibble bytes[bo+48, bo+175]
				float d = GgufReader.f16ToF32(readLE16(raw, bo));
				float dmin = GgufReader.f16ToF32(readLE16(raw, bo + 2));

				int qi = 0;
				for (int g = 0; g < 4; g++) {
					int s0 = g * 2;
					int s1 = s0 + 1;
					float scale0 = d * q4kScaleRaw(raw, scBase, s0);
					float min0 = dmin * q4kMinRaw(raw, scBase, s0);
					float scale1 = d * q4kScaleRaw(raw, scBase, s1);
					float min1 = dmin * q4kMinRaw(raw, scBase, s1);
					int hiBit0 = g * 2;
					int hiBit1 = g * 2 + 1;

					for (int l = 0; l < 32; l++) {
						int lo = raw[qsBase + qi + l] & 0x0F;
						int hi = (raw[qhBase + l] >>> hiBit0) & 1;
						acc += (scale0 * (lo | (hi << 4)) - min0) * x[xBase + g * 64 + l];
					}
					for (int l = 0; l < 32; l++) {
						int lo = (raw[qsBase + qi + l] >>> 4) & 0x0F;
						int hi = (raw[qhBase + l] >>> hiBit1) & 1;
						acc += (scale1 * (lo | (hi << 4)) - min1) * x[xBase + g * 64 + 32 + l];
					}
					qi += 32;
				}
				xBase += BLOCK_SIZE;
			}
			y[r] = acc;
		});
		return y;
	}

	// ── Q6_K raw bytes matVec ─────────────────────────────────────────────────

	/**
	 * Q6_K block-wise matrix–vector multiply.
	 *
	 * Block layout: [ql:128][qh:64][sc:16][d:f16] = 210 bytes per 256 elements.
	 * Signed 6-bit values in [-32,31], scaled by d * sc[].
	 *
	 * No per-row heap allocations: ql, qh, sc are read directly from raw[].
	 */
	private static float[] matVecQ6Kraw(MemorySegment weights, float[] x, int rowStart, int rowEnd, int cols) {
		final int BLOCK_SIZE = 256;
		final int BLOCK_BYTES = 210;
		final int blocksPerRow = cols / BLOCK_SIZE;
		final int bytesPerRow = blocksPerRow * BLOCK_BYTES;
		int rows = rowEnd - rowStart;
		float[] y = new float[rows];

		CpuThreads.forEach(rows, r -> {
			final byte[] raw = WeightBytes.row(weights, (long) (rowStart + r) * bytesPerRow, bytesPerRow);
			int rowByteOffset = 0;
			float acc = 0f;
			int xBase = 0;

			for (int b = 0; b < blocksPerRow; b++) {
				int bo = rowByteOffset + b * BLOCK_BYTES;
				// layout: ql[128] at bo, qh[64] at bo+128, sc[16] at bo+192, d:f16 at bo+208
				float d = GgufReader.f16ToF32(readLE16(raw, bo + 208));

				for (int half = 0; half < 2; half++) {
					int qlOff = bo + half * 64; // ql base for this half
					int qhOff = bo + 128 + half * 32; // qh base for this half
					int scOff = bo + 192 + half * 8; // sc base for this half
					int xOff = xBase + half * 128;

					for (int l = 0; l < 32; l++) {
						int is = l / 16;
						int qlL = raw[qlOff + l] & 0xFF;
						int qlL2 = raw[qlOff + l + 32] & 0xFF;
						int qhL = raw[qhOff + l] & 0xFF;

						int q1 = ((qlL & 0x0F) | (((qhL >> 0) & 3) << 4)) - 32;
						int q2 = ((qlL2 & 0x0F) | (((qhL >> 2) & 3) << 4)) - 32;
						int q3 = ((qlL >> 4) | (((qhL >> 4) & 3) << 4)) - 32;
						int q4 = ((qlL2 >> 4) | (((qhL >> 6) & 3) << 4)) - 32;

						float d1 = d * raw[scOff + is];
						float d2 = d * raw[scOff + is + 2];
						float d3 = d * raw[scOff + is + 4];
						float d4 = d * raw[scOff + is + 6];

						acc += d1 * q1 * x[xOff + l];
						acc += d2 * q2 * x[xOff + l + 32];
						acc += d3 * q3 * x[xOff + l + 64];
						acc += d4 * q4 * x[xOff + l + 96];
					}
				}
				xBase += BLOCK_SIZE;
			}
			y[r] = acc;
		});
		return y;
	}

	/** Element-wise add {@code bias} into {@code x} when bias is non-null (Qwen2 QKV bias). */
	private static void addInPlace(float[] x, float[] bias) {
		if (bias == null)
			return;
		for (int i = 0; i < x.length; i++)
			x[i] += bias[i];
	}

	/**
	 * Rotary position embeddings (RoPE). Applied in-place to x[nHeads * headDim],
	 * treating each head independently.
	 *
	 * This is ADJACENT-pair rotation: (x[2i], x[2i+1]), right for LLaMA-family
	 * files, whose W_Q and W_K rows the converter pre-permuted to match it. Using
	 * split-half pairing (x[i], x[i+headDim/2]) on those files produces wrong
	 * attention scores; the reverse holds for files converted without the
	 * permutation. See {@link RopePairing} and {@link #ropePairingFor}.
	 *
	 * The cosines and sines come from {@link RopeTable}, computed once per position
	 * with the same expressions this method used to evaluate per head and per
	 * layer, so the result is bit-identical.
	 */
	static void rope(float[] x, int pos, int nHeads, int headDim, float ropeTheta) {
		RopeTable table = RopeTable.of(headDim, ropeTheta);
		float[] cs = table.block(pos);
		if (cs == null) {
			ropeComputed(x, pos, nHeads, headDim, ropeTheta);
			return;
		}
		int row = table.rowOffset(pos);
		int pairs = headDim / 2;
		for (int h = 0; h < nHeads; h++) {
			int base = h * headDim;
			for (int i = 0; i < pairs; i++) {
				float cosA = cs[row + 2 * i];
				float sinA = cs[row + 2 * i + 1];
				float x0 = x[base + 2 * i];
				float x1 = x[base + 2 * i + 1];
				x[base + 2 * i] = x0 * cosA - x1 * sinA;
				x[base + 2 * i + 1] = x0 * sinA + x1 * cosA;
			}
		}
	}

	/** Adjacent rotation computing each angle in place: positions past {@link RopeTable#MAX_POSITIONS}. */
	private static void ropeComputed(float[] x, int pos, int nHeads, int headDim, float ropeTheta) {
		for (int h = 0; h < nHeads; h++) {
			int base = h * headDim;
			for (int i = 0; i < headDim / 2; i++) {
				double freq = 1.0 / Math.pow(ropeTheta, (2.0 * i) / headDim);
				double angle = pos * freq;
				float cosA = (float) Math.cos(angle);
				float sinA = (float) Math.sin(angle);
				float x0 = x[base + 2 * i];
				float x1 = x[base + 2 * i + 1];
				x[base + 2 * i] = x0 * cosA - x1 * sinA;
				x[base + 2 * i + 1] = x0 * sinA + x1 * cosA;
			}
		}
	}

	/**
	 * {@link #rope(float[], int, int, int, float)} with an explicit pair layout.
	 * {@link RopePairing#ADJACENT} is that method; {@link RopePairing#SPLIT_HALF}
	 * rotates {@code (x[i], x[i + headDim/2])} with the same per-pair frequency and
	 * the same per-step rounding. Both read their angles from {@link RopeTable}.
	 */
	static void rope(float[] x, int pos, int nHeads, int headDim, float ropeTheta, RopePairing pairing) {
		if (pairing == RopePairing.ADJACENT) {
			rope(x, pos, nHeads, headDim, ropeTheta);
			return;
		}
		int half = headDim / 2;
		RopeTable table = RopeTable.of(headDim, ropeTheta);
		float[] cs = table.block(pos);
		if (cs == null) {
			ropeSplitHalfComputed(x, pos, nHeads, headDim, ropeTheta);
			return;
		}
		int row = table.rowOffset(pos);
		for (int h = 0; h < nHeads; h++) {
			int base = h * headDim;
			for (int i = 0; i < half; i++) {
				float cosA = cs[row + 2 * i];
				float sinA = cs[row + 2 * i + 1];
				float x0 = x[base + i];
				float x1 = x[base + i + half];
				x[base + i] = x0 * cosA - x1 * sinA;
				x[base + i + half] = x0 * sinA + x1 * cosA;
			}
		}
	}

	/** Split-half rotation computing each angle in place: positions past {@link RopeTable#MAX_POSITIONS}. */
	private static void ropeSplitHalfComputed(float[] x, int pos, int nHeads, int headDim, float ropeTheta) {
		int half = headDim / 2;
		for (int h = 0; h < nHeads; h++) {
			int base = h * headDim;
			for (int i = 0; i < half; i++) {
				double freq = 1.0 / Math.pow(ropeTheta, (2.0 * i) / headDim);
				double angle = pos * freq;
				float cosA = (float) Math.cos(angle);
				float sinA = (float) Math.sin(angle);
				float x0 = x[base + i];
				float x1 = x[base + i + half];
				x[base + i] = x0 * cosA - x1 * sinA;
				x[base + i + half] = x0 * sinA + x1 * cosA;
			}
		}
	}

	/**
	 * Grouped-query attention (GQA). q[numHeads * headDim], kCache/vCache contain
	 * the keys/values for all positions 0..seqLen-1; the row attends over the last
	 * {@code window} of them (0: all). Returns the attended output, same shape as q.
	 */
	private float[] gqa(float[] q, float[] kCache, float[] vCache, int seqLen, int window) {
		float[] out = new float[cfg.numHeads() * cfg.headDim()];
		float[] scores = new float[seqLen];
		GqaMath.attend(q, kCache, vCache, seqLen, out, scores,
				cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(), cfg.kvDim(), window);
		return out;
	}

	/** In-place softmax over scores[0..n). */
	static void softmax(float[] scores, int n) {
		float max = Float.NEGATIVE_INFINITY;
		for (int i = 0; i < n; i++)
			if (scores[i] > max)
				max = scores[i];
		float sum = 0f;
		for (int i = 0; i < n; i++) {
			scores[i] = (float) Math.exp(scores[i] - max);
			sum += scores[i];
		}
		for (int i = 0; i < n; i++)
			scores[i] /= sum;
	}

	/** SiLU activation: x * sigmoid(x) */
	static float silu(float x) {
		return x / (1f + (float) Math.exp(-x));
	}

	/** Element-wise vector addition (returns new array). */
	static float[] add(float[] a, float[] b) {
		float[] out = new float[a.length];
		for (int i = 0; i < a.length; i++)
			out[i] = a[i] + b[i];
		return out;
	}
}