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
import java.util.Arrays;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.Map;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KvRows;
import cab.ml.juno.kvcache.DenseKvTensor;
import cab.ml.juno.kvcache.KvSessionStamp;
import cab.ml.juno.kvcache.PagedKvArena;
import cab.ml.juno.kvcache.SessionKvLayout;
import cab.ml.juno.kvcache.SessionKvTensor;
import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraTrainContext;
import cab.ml.juno.lora.QaLoraAdapter;

/**
 * Phi-3 LoRA training and playback handler.
 *
 * <p>Mirrors {@link LoraTrainableHandler} but uses Phi-3's fused
 * {@code attn_qkv.weight} and {@code ffn_up.weight} tensors together with
 * NeoX-style RoPE and per-dimension rope factors ({@link Phi3Rope}).
 * Adapters are applied to logical slices via row-range matVec on the fused
 * quantised weights; backward concatenates logical slice gradients and
 * dispatches one adjoint matVec per physical tensor.
 *
 * <p>Truncated BPTT (no KV cross-position gradient). When the MatVec backend
 * is a {@link GpuMatVec}, physical fused projections are uploaded via
 * {@link LoraResidentWeights}: expanded for training (forward and transpose), as
 * plain inference holds them for playback; otherwise CPU quantised matmul. DoRA is not enabled in the Phi-3 variant.
 */
public final class Phi3LoraTrainableHandler implements LoraTrainingHandler, LoraServingHandler {

	private static final Logger log = Logger.getLogger(Phi3LoraTrainableHandler.class.getName());

	private record LayerState(
			float[] xIn,        // residual stream before this layer [H]
			float[] xNorm1,     // after pre-attention rmsNorm [H]
			float[] qPostRope,  // Q after RoPE [numHeads*headDim = H]
			float[][] attnW,    // attention weights per head [numHeads][seqLen]
			float[] attnOut,    // attention output before wo [H]
			float[] xRes2,      // xIn + attnProj [H]
			float[] xNorm2,     // after pre-FFN rmsNorm [H]
			float[] gate,       // FFN gate output [I]
			float[] up,         // FFN up output [I]
			float[] hiddenAct   // silu(gate) * up [I]
	) {
	}

	// ── Frozen weights ────────────────────────────────────────────────────────

	private final LlamaConfig cfg;
	private final Phi3RopeConfig ropeCfg;
	/** Per local layer: its attention window ({@link SlidingWindow}), 0 for none. */
	private final int[] layerWindows;
	private final int startLayer, endLayer;
	private final boolean hasEmbeddings, hasOutputProj;

	private final float[] tokenEmbd;
	private final float[] outputNorm;
	private final float[] outputProj;

	private final float[][] attnNorm; // [L][H]
	private final float[][] ffnNorm;  // [L][H]

	// Fused QKV: [H + kvDim + kvDim, H]. wo: [H, H]. Fused gate+up: [2I, H]. wDown: [H, I].
	private final GgufReader.QuantizedTensor[] attnQkv;
	private final GgufReader.QuantizedTensor[] wo;
	private final GgufReader.QuantizedTensor[] ffnGateUp;
	private final GgufReader.QuantizedTensor[] wDown;

	private LoraResidentWeights.UploadSlot[] attnQkvDev;
	private LoraResidentWeights.UploadSlot[] woDev;
	private LoraResidentWeights.UploadSlot[] ffnGateUpDev;
	private LoraResidentWeights.UploadSlot[] wDownDev;
	private ResidentWeightMatrix outputProjDev;

	// ── LoRA adapters ─────────────────────────────────────────────────────────

	private final LoraAdapterSet loraAdapters;
	/** With {@code --lora-serve}: the adapters picked per request; null = every request plays loraAdapters. */
	private volatile cab.ml.juno.lora.LoraAdapterCatalog servedAdapters;
	private LoraTrainContext trainCtx = LoraTrainContext.disabled();
	private int trainTokenPos;

	// ── Inference KV cache ────────────────────────────────────────────────────

	private final Map<String, SessionKvTensor[]> kvCacheK = new ConcurrentHashMap<>();
	private final Map<String, SessionKvTensor[]> kvCacheV = new ConcurrentHashMap<>();
	private final SessionKvLayout kvLayout;

	// ── Factory ───────────────────────────────────────────────────────────────

	public static Phi3LoraTrainableHandler load(Path modelPath, ShardContext context, LoraAdapterSet adapters)
			throws IOException {
		return load(modelPath, context, adapters, ForwardPassHandlerLoader.selectLoraBackend());
	}

	/**
	 * Load a Phi-3 shard with LoRA adapters. GPU backends upload physical fused
	 * projections via {@link LoraResidentWeights}; CPU keeps quantised matmul.
	 */
	public static Phi3LoraTrainableHandler load(Path modelPath, ShardContext context, LoraAdapterSet adapters,
			MatVec backend) throws IOException {
		log.info("Loading Phi-3 LoRA handler: layers " + context.startLayer() + "-" + context.endLayer()
				+ "  adapters=" + adapters.size() + "  backend=" + backend.getClass().getSimpleName()
				+ "  file=" + modelPath);
		try (GgufReader r = GgufReader.open(modelPath)) {
			LlamaConfig cfg = LlamaConfig.from(r);
			LoraModelLayout layout = LoraModelLayout.phi3(cfg);
			LoraInitializer.validate(adapters, layout);
			return new Phi3LoraTrainableHandler(r, cfg, context, adapters, backend);
		}
	}

	private Phi3LoraTrainableHandler(GgufReader r, LlamaConfig cfg, ShardContext ctx, LoraAdapterSet adapters,
			MatVec backend) throws IOException {
		this.cfg = cfg;
		this.ropeCfg = Phi3RopeConfig.from(r, cfg);
		this.loraAdapters = adapters;
		this.startLayer = ctx.startLayer();
		this.layerWindows = SlidingWindow.forShard(r, ctx, log);
		this.endLayer = ctx.endLayer();
		this.hasEmbeddings = ctx.hasEmbeddings();
		this.hasOutputProj = ctx.hasOutputProjection();
		this.kvLayout = SessionKvLayout.fromEnv(cfg.kvDim());
		log.info(kvLayout.policySummary());
		if (!kvLayout.cacheTypes().isDefault()) {
			log.warning("LoRA training uses ephemeral float KV for teacher-forced forward; "
					+ kvLayout.cacheTypes().policySummary() + " applies to inference / --lora-play maps only.");
		}
		if (kvLayout.usesPaged()) {
			log.warning("LoRA training uses ephemeral float KV (schedule=continuous / kv-page-size "
					+ "are no-ops for train); paged KV applies to inference / --lora-play maps only.");
		}

		int L = endLayer - startLayer;
		this.tokenEmbd = hasEmbeddings ? r.tensor("token_embd.weight") : null;
		this.outputNorm = hasOutputProj ? r.tensor("output_norm.weight") : null;
		this.outputProj = hasOutputProj ? loadOutputProjection(r) : null;

		attnNorm = new float[L][];
		ffnNorm = new float[L][];
		attnQkv = new GgufReader.QuantizedTensor[L];
		wo = new GgufReader.QuantizedTensor[L];
		ffnGateUp = new GgufReader.QuantizedTensor[L];
		wDown = new GgufReader.QuantizedTensor[L];

		for (int li = 0; li < L; li++) {
			int i = li + startLayer;
			attnNorm[li] = r.tensor("blk." + i + ".attn_norm.weight");
			ffnNorm[li] = r.tensor("blk." + i + ".ffn_norm.weight");
			attnQkv[li] = r.tensorRaw("blk." + i + ".attn_qkv.weight");
			wo[li] = r.tensorRaw("blk." + i + ".attn_output.weight");
			ffnGateUp[li] = r.tensorRaw("blk." + i + ".ffn_up.weight");
			wDown[li] = r.tensorRaw("blk." + i + ".ffn_down.weight");
		}

		attnQkvDev = woDev = ffnGateUpDev = wDownDev = null;
		outputProjDev = null;
		if (backend instanceof GpuMatVec gpu)
			uploadResidentWeights(gpu, r, L);
	}

	private void uploadResidentWeights(GpuMatVec gpu, GgufReader r, int L) {
		boolean packed = LoraMmqPolicy.enabledForPlayback(gpu);
		ExpandedWeightsNotice.announceLoraPlayback("Phi-3 LoRA", r, gpu, false);
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int I = cfg.intermediateSize();
		LoraResidentWeights.UploadSlot[] qkvD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] woD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] gateUpD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] downD = new LoraResidentWeights.UploadSlot[L];
		ResidentWeightMatrix[] outHolder = new ResidentWeightMatrix[1];
		Runnable closer = () -> {
			LoraResidentWeights.closeSlots(qkvD);
			LoraResidentWeights.closeSlots(woD);
			LoraResidentWeights.closeSlots(gateUpD);
			LoraResidentWeights.closeSlots(downD);
			LoraResidentWeights.closeQuietly(outHolder[0]);
			outHolder[0] = null;
		};
		Runnable attempt = () -> {
			if (packed)
				log.info(MmqOptions.ENABLED_NOTICE + " (mmq=" + MmqOptions.fromEnv().policyLabel() + ", LoRA playback)");
			String form = (packed ? "packed, else " : "")
					+ (LoraResidentWeights.expandedBytes(gpu) == Short.BYTES ? "FP16" : "FP32");
			log.info("Phi-3 LoRA: uploading fused projection weights to GPU (" + form + ")…");
			for (int li = 0; li < L; li++) {
				qkvD[li] = LoraResidentWeights.uploadSlot(gpu, attnQkv[li], H + 2 * kvDim, H, packed);
				woD[li] = LoraResidentWeights.uploadSlot(gpu, wo[li], H, H, packed);
				gateUpD[li] = LoraResidentWeights.uploadSlot(gpu, ffnGateUp[li], 2 * I, H, packed);
				downD[li] = LoraResidentWeights.uploadSlot(gpu, wDown[li], H, I, packed);
			}
			if (outputProj != null)
				log.info("Phi-3 LoRA: output projection kept on CPU (dense LM head)");
			this.attnQkvDev = qkvD;
			this.woDev = woD;
			this.ffnGateUpDev = gateUpD;
			this.wDownDev = downD;
			this.outputProjDev = outHolder[0];
			log.info("Phi-3 LoRA: GPU weight upload complete (" + form + ").");
		};
		if (LoraMmqPolicy.holdsAsInference())
			LoraResidentUpload.runPlayback(log, closer, attempt);
		else
			LoraResidentUpload.run(gpu, log, closer, attempt);
	}

	private static float[] loadOutputProjection(GgufReader r) throws IOException {
		if (r.hasTensor("output.weight"))
			return r.tensor("output.weight");
		log.info("output.weight absent — using tied embeddings");
		return r.tensor("token_embd.weight");
	}

	// ── ForwardPassHandler (inference) ────────────────────────────────────────

	@Override
	public ForwardResult forward(ForwardRequest request, ShardContext context) {
		long t0 = System.nanoTime();
		ForwardPassEvent evt = new ForwardPassEvent();
		evt.begin();

		float[] x = getInitialActivation(request);
		x = runLayers(x, request.requestId(), request.startPosition());

		ForwardResult result;
		if (hasOutputProj) {
			float[] logits = outputProjection(x);
			result = ForwardResult.logits(request.requestId(), logits, System.nanoTime() - t0);
		} else {
			result = ForwardResult.activations(request.requestId(), x, System.nanoTime() - t0);
		}

		evt.handlerType = "phi3-lora";
		evt.requestId = request.requestId();
		evt.startPosition = request.startPosition();
		evt.layerCount = endLayer - startLayer;
		evt.hasOutputProjection = hasOutputProj;
		evt.commit();
		return result;
	}

	@Override
	public Optional<float[]> lastRmsHiddenForEmbedding(ForwardRequest request, ShardContext context) {
		if (!hasOutputProj)
			return Optional.empty();
		float[] x = getInitialActivation(request);
		x = runLayers(x, request.requestId(), request.startPosition());
		return Optional.of(LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps()));
	}

	@Override
	public int contextLimit() {
		return Math.min(DenseKvTensor.MAX_SEQ_LEN, ropeCfg.positionLimit());
	}

	@Override
	public void shiftKv(String requestId, int seqLen, int keep, int discard) {
		HandlerContextShift.shiftHost(kvCacheK, kvCacheV, requestId, seqLen, keep, discard,
				Phi3Rope.shift(cfg.headDim(), ropeCfg), cfg.numKvHeads());
	}

	/** Package-private for testing: the request's host K (index 0) and V (index 1) layers, or null. */
	SessionKvTensor[][] hostKv(String requestId) {
		SessionKvTensor[] k = kvCacheK.get(requestId);
		return k == null ? null : new SessionKvTensor[][] { k, kvCacheV.get(requestId) };
	}


	/**
	 * Drops {@code requestId}'s KV: paged layers return their pages to the pool, dense layers go with the map entry.
	 * Without it every finished request's KV stayed held for the life of the process. The layers are released
	 * rather than kept for the next request, since this handler does not track which requests have a pass running.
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
		SessionKvLayout.releaseLayers(kvCacheK.remove(requestId));
		SessionKvLayout.releaseLayers(kvCacheV.remove(requestId));
	}

	@Override
	public long saveKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		return HandlerKvSnapshot.save("Phi-3 LoRA", kvCacheK, kvCacheV, requestId, stamp, file);
	}

	/** Host rows from the file through {@link HandlerKvSnapshot}; this handler attends on the CPU only. */
	@Override
	public long restoreKv(String requestId, KvSessionStamp stamp, java.nio.file.Path file) throws java.io.IOException {
		HandlerKvSnapshot.Restored r = HandlerKvSnapshot.read(kvLayout, endLayer - startLayer, requestId, stamp, file);
		HandlerKvSnapshot.install(kvCacheK, kvCacheV, requestId, r);
		return r.bytes();
	}

	@Override
	public PagedKvArena pagedKvArena() {
		return HandlerKvShare.pagedArena(kvLayout);
	}

	@Override
	public boolean isReady() {
		return true;
	}

	@Override
	public void releaseGpuResources() {
		LoraResidentWeights.closeSlots(attnQkvDev);
		LoraResidentWeights.closeSlots(woDev);
		LoraResidentWeights.closeSlots(ffnGateUpDev);
		LoraResidentWeights.closeSlots(wDownDev);
		LoraResidentWeights.closeQuietly(outputProjDev);
		attnQkvDev = woDev = ffnGateUpDev = wDownDev = null;
		outputProjDev = null;
	}

	private float[] getInitialActivation(ForwardRequest req) {
		if (hasEmbeddings) {
			int[] ids = req.tokenIds();
			int actualVocab = tokenEmbd.length / cfg.hiddenDim();
			int id = Math.max(0, Math.min(ids[ids.length - 1], actualVocab - 1));
			float[] x = new float[cfg.hiddenDim()];
			System.arraycopy(tokenEmbd, id * cfg.hiddenDim(), x, 0, cfg.hiddenDim());
			return x;
		}
		return req.activations().clone();
	}

	private float[] runLayers(float[] x, String requestId, int pos) {
		LoraAdapterSet set = adaptersFor(requestId);
		int L = endLayer - startLayer;
		int kvDim = cfg.kvDim();
		kvCacheK.computeIfAbsent(requestId, k -> newKLayers(k, L));
		kvCacheV.computeIfAbsent(requestId, k -> newVLayers(k, L));
		SessionKvTensor[] kC = kvCacheK.get(requestId);
		SessionKvTensor[] vC = kvCacheV.get(requestId);
		for (int li = 0; li < L; li++) {
			kC[li].ensureCapacity(pos);
			vC[li].ensureCapacity(pos);
		}

		for (int li = 0; li < L; li++)
			x = inferenceLayer(set, x, li, pos, kC[li], vC[li]);
		return x;
	}

	private float[] inferenceLayer(LoraAdapterSet set, float[] x, int li, int pos,
			SessionKvTensor kCacheLayer, SessionKvTensor vCacheLayer) {
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[][] qkv = fusedQkv(li, xNorm1);
		float[] q = qkv[0];
		float[] k = qkv[1];
		float[] v = qkv[2];

		applyLoraInPlace(set, q, li, "wq", xNorm1);
		applyLoraInPlace(set, k, li, "wk", xNorm1);
		applyLoraInPlace(set, v, li, "wv", xNorm1);

		Phi3Rope.ropeExt(q, pos, cfg.numHeads(), cfg.headDim(), ropeCfg);
		Phi3Rope.ropeExt(k, pos, cfg.numKvHeads(), cfg.headDim(), ropeCfg);

		kCacheLayer.writeToken(pos, k);
		vCacheLayer.writeToken(pos, v);

		int seqLen = pos + 1;
		KvRows kView = kCacheLayer.attentionRows(seqLen);
		KvRows vView = vCacheLayer.attentionRows(seqLen);
		float[] attnOut = gqa(q, kView, vView, seqLen, layerWindows[li]);
		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, H);
		applyLoraInPlace(set, attnProj, li, "wo", attnOut);
		float[] x2 = LlamaTransformerHandler.add(x, attnProj);

		float[] xNorm2 = LlamaTransformerHandler.rmsNorm(x2, ffnNorm[li], cfg.rmsNormEps());
		float[] ffnOut = ffn(set, xNorm2, li);
		return LlamaTransformerHandler.add(x2, ffnOut);
	}

	/** Ephemeral float[] KV buffers (evaluateLoss / local teacher forcing). */
	private float[] inferenceLayer(LoraAdapterSet set, float[] x, int li, int pos, float[] kCacheLayer, float[] vCacheLayer) {
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[][] qkv = fusedQkv(li, xNorm1);
		float[] q = qkv[0];
		float[] k = qkv[1];
		float[] v = qkv[2];

		applyLoraInPlace(set, q, li, "wq", xNorm1);
		applyLoraInPlace(set, k, li, "wk", xNorm1);
		applyLoraInPlace(set, v, li, "wv", xNorm1);

		Phi3Rope.ropeExt(q, pos, cfg.numHeads(), cfg.headDim(), ropeCfg);
		Phi3Rope.ropeExt(k, pos, cfg.numKvHeads(), cfg.headDim(), ropeCfg);

		System.arraycopy(k, 0, kCacheLayer, pos * kvDim, kvDim);
		System.arraycopy(v, 0, vCacheLayer, pos * kvDim, kvDim);

		float[] attnOut = gqa(q, kCacheLayer, vCacheLayer, pos + 1, layerWindows[li]);
		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, H);
		applyLoraInPlace(set, attnProj, li, "wo", attnOut);
		float[] x2 = LlamaTransformerHandler.add(x, attnProj);

		float[] xNorm2 = LlamaTransformerHandler.rmsNorm(x2, ffnNorm[li], cfg.rmsNormEps());
		float[] ffnOut = ffn(set, xNorm2, li);
		return LlamaTransformerHandler.add(x2, ffnOut);
	}

	private float[] outputProjection(float[] x) {
		float[] xn = LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps());
		int actualVocab = outputProj.length / cfg.hiddenDim();
		return LoraResidentWeights.matVecDense(outputProj, outputProjDev, xn, actualVocab, cfg.hiddenDim());
	}

	private float[] ffn(LoraAdapterSet set, float[] xNorm2, int li) {
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		float[][] gateUp = fusedGateUp(li, xNorm2);
		float[] gate = gateUp[0];
		float[] up = gateUp[1];
		applyLoraInPlace(set, gate, li, "wgate", xNorm2);
		applyLoraInPlace(set, up, li, "wup", xNorm2);
		float[] hidden = new float[I];
		for (int i = 0; i < I; i++)
			hidden[i] = LlamaTransformerHandler.silu(gate[i]) * up[i];
		float[] down = LoraResidentWeights.matVec(wDown[li], wDownDev != null ? wDownDev[li] : null, hidden, H, I);
		applyLoraInPlace(set, down, li, "wdown", hidden);
		return down;
	}

	/** Physical fused QKV: one resident sgemv + slice, or CPU row-range matVec. */
	private float[][] fusedQkv(int li, float[] xNorm1) {
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		LoraResidentWeights.UploadSlot dev = attnQkvDev != null ? attnQkvDev[li] : null;
		if (dev != null) {
			float[] qkv = dev.sgemv(xNorm1);
			return new float[][] {
					Arrays.copyOfRange(qkv, 0, H),
					Arrays.copyOfRange(qkv, H, H + kvDim),
					Arrays.copyOfRange(qkv, H + kvDim, H + 2 * kvDim)
			};
		}
		return new float[][] {
				LlamaTransformerHandler.matVec(attnQkv[li], xNorm1, 0, H, H),
				LlamaTransformerHandler.matVec(attnQkv[li], xNorm1, H, H + kvDim, H),
				LlamaTransformerHandler.matVec(attnQkv[li], xNorm1, H + kvDim, H + 2 * kvDim, H)
		};
	}

	/** Physical fused gate+up: one resident sgemv + slice, or CPU row-range matVec. */
	private float[][] fusedGateUp(int li, float[] xNorm2) {
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		LoraResidentWeights.UploadSlot dev = ffnGateUpDev != null ? ffnGateUpDev[li] : null;
		if (dev != null) {
			float[] gateUp = dev.sgemv(xNorm2);
			return new float[][] {
					Arrays.copyOfRange(gateUp, 0, I),
					Arrays.copyOfRange(gateUp, I, 2 * I)
			};
		}
		return new float[][] {
				LlamaTransformerHandler.matVec(ffnGateUp[li], xNorm2, 0, I, H),
				LlamaTransformerHandler.matVec(ffnGateUp[li], xNorm2, I, 2 * I, H)
		};
	}

	// ── Training step ─────────────────────────────────────────────────────────

	@Override
	public LoraGradientResult computeGradients(int[] tokens) {
		return computeGradients(tokens, null, LoraTrainContext.disabled());
	}

	@Override
	public LoraGradientResult computeGradients(int[] tokens, boolean[] lossMask) {
		return computeGradients(tokens, lossMask, LoraTrainContext.disabled());
	}

	@Override
	public LoraGradientResult computeGradients(int[] tokens, boolean[] lossMask, LoraTrainContext ctx) {
		if (tokens.length < 2)
			throw new IllegalArgumentException("tokens.length must be >= 2");
		int T = tokens.length - 1;
		if (lossMask != null && lossMask.length != T)
			throw new IllegalArgumentException("lossMask.length must equal tokens.length - 1");

		trainCtx = ctx != null ? ctx : LoraTrainContext.disabled();
		try {
			int L = endLayer - startLayer;
			int H = cfg.hiddenDim();
			int kvDim = cfg.kvDim();

			LayerState[][] allStates = new LayerState[T][L];
			float[][] allXFinal = new float[T][];
			float[][] allXNormFinal = new float[T][];
			float[][] allProbs = new float[T][];

			float[][] kCache = new float[L][T * kvDim];
			float[][] vCache = new float[L][T * kvDim];

			long t0 = System.currentTimeMillis();
			for (int pos = 0; pos < T; pos++) {
				trainTokenPos = pos;
				float[] x = embedding(tokens[pos]);
				for (int li = 0; li < L; li++) {
					allStates[pos][li] = forwardLayerStore(x, li, pos, kCache[li], vCache[li]);
					x = computeLayerOutput(allStates[pos][li], li);
				}
				if (hasOutputProj) {
					allXFinal[pos] = x.clone();
					allXNormFinal[pos] = LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps());
					int actualVocab = outputProj.length / H;
					float[] logits = LoraResidentWeights.matVecDense(outputProj, outputProjDev, allXNormFinal[pos],
							actualVocab, H);
					allProbs[pos] = softmaxCopy(logits);
				}
			}
			long forwardMs = System.currentTimeMillis() - t0;

			float lossSum = 0f;
			int predictionCount = 0;
			for (int pos = 0; pos < T; pos++) {
				if (lossMask != null && !lossMask[pos])
					continue;
				int target = tokens[pos + 1];
				if (allProbs[pos] != null)
					lossSum -= (float) Math.log(Math.max(allProbs[pos][target], 1e-9f));
				predictionCount++;
			}

			long t1 = System.currentTimeMillis();
			int actualVocab = hasOutputProj ? outputProj.length / H : 0;
			for (int pos = 0; pos < T; pos++) {
				if (lossMask != null && !lossMask[pos])
					continue;
				trainTokenPos = pos;
				int target = tokens[pos + 1];

				float[] gradX;
				if (hasOutputProj) {
					float[] gradLogits = allProbs[pos].clone();
					gradLogits[target] -= 1.0f;
					float[] gradXNormFinal = LoraResidentWeights.transposedMatVecDense(outputProj, outputProjDev,
							gradLogits, actualVocab, H);
					gradX = LoraTrainingMath.rmsNormBackward(allXFinal[pos], outputNorm, gradXNormFinal,
							cfg.rmsNormEps());
				} else {
					gradX = new float[H];
				}

				for (int li = L - 1; li >= 0; li--) {
					gradX = backwardLayer(gradX, li, pos, allStates[pos][li], kCache[li], vCache[li], pos + 1);
				}
			}
			long backwardMs = System.currentTimeMillis() - t1;

			return new LoraGradientResult(lossSum, predictionCount, forwardMs, backwardMs);
		} finally {
			trainCtx = LoraTrainContext.disabled();
		}
	}

	@Override
	public LoraGradientResult evaluateLoss(int[] tokens) {
		return evaluateLoss(tokens, null);
	}

	@Override
	public LoraGradientResult evaluateLoss(int[] tokens, boolean[] lossMask) {
		if (tokens.length < 2)
			throw new IllegalArgumentException("tokens.length must be >= 2");
		int T = tokens.length - 1;
		if (lossMask != null && lossMask.length != T)
			throw new IllegalArgumentException("lossMask.length must equal tokens.length - 1");

		trainCtx = LoraTrainContext.disabled();
		int L = endLayer - startLayer;
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		float[][] kCache = new float[L][T * kvDim];
		float[][] vCache = new float[L][T * kvDim];

		long t0 = System.currentTimeMillis();
		float lossSum = 0f;
		int predictionCount = 0;
		for (int pos = 0; pos < T; pos++) {
			float[] x = embedding(tokens[pos]);
			for (int li = 0; li < L; li++)
				x = inferenceLayer(loraAdapters, x, li, pos, kCache[li], vCache[li]);
			if (lossMask != null && !lossMask[pos])
				continue;
			if (hasOutputProj) {
				float[] xn = LlamaTransformerHandler.rmsNorm(x, outputNorm, cfg.rmsNormEps());
				int actualVocab = outputProj.length / H;
				float[] logits = LoraResidentWeights.matVecDense(outputProj, outputProjDev, xn, actualVocab, H);
				float[] probs = softmaxCopy(logits);
				lossSum -= (float) Math.log(Math.max(probs[tokens[pos + 1]], 1e-9f));
			}
			predictionCount++;
		}
		long forwardMs = System.currentTimeMillis() - t0;
		return new LoraGradientResult(lossSum, predictionCount, forwardMs, 0L);
	}

	@Override
	public LoraAdapterSet adapters() {
		return loraAdapters;
	}

	@Override
	public String architecture() {
		return cfg.architecture();
	}

	@Override
	public LoraModelLayout layout() {
		return LoraModelLayout.phi3(cfg);
	}

	public LlamaConfig config() {
		return cfg;
	}

	Phi3RopeConfig ropeConfig() {
		return ropeCfg;
	}

	// ── Training forward with capture ─────────────────────────────────────────

	private float[] embedding(int tokenId) {
		if (!hasEmbeddings)
			throw new IllegalStateException("shard does not own embeddings");
		int actualVocab = tokenEmbd.length / cfg.hiddenDim();
		tokenId = Math.max(0, Math.min(tokenId, actualVocab - 1));
		float[] x = new float[cfg.hiddenDim()];
		System.arraycopy(tokenEmbd, tokenId * cfg.hiddenDim(), x, 0, cfg.hiddenDim());
		return x;
	}

	private LayerState forwardLayerStore(float[] x, int li, int pos, float[] kCacheLayer, float[] vCacheLayer) {
		int H = cfg.hiddenDim();
		int kvDim = cfg.kvDim();
		int NH = cfg.numHeads();
		int Hd = cfg.headDim();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[][] qkv = fusedQkv(li, xNorm1);
		float[] q = qkv[0];
		float[] k = qkv[1];
		float[] v = qkv[2];

		applyLoraInPlace(loraAdapters, q, li, "wq", xNorm1);
		applyLoraInPlace(loraAdapters, k, li, "wk", xNorm1);
		applyLoraInPlace(loraAdapters, v, li, "wv", xNorm1);

		Phi3Rope.ropeExt(q, pos, cfg.numHeads(), Hd, ropeCfg);
		Phi3Rope.ropeExt(k, pos, cfg.numKvHeads(), Hd, ropeCfg);

		float[] qPostRope = q.clone();
		System.arraycopy(k, 0, kCacheLayer, pos * kvDim, kvDim);
		System.arraycopy(v, 0, vCacheLayer, pos * kvDim, kvDim);

		int seqLen = pos + 1;
		float scale = (float) (1.0 / Math.sqrt(Hd));
		float[] attnOut = new float[H];
		float[][] attnW = new float[NH][seqLen];
		// Rows before the layer's window keep weight 0, so backward sends them no gradient.
		int lo = GqaMath.firstKey(seqLen, layerWindows[li]);
		float[] scores = new float[seqLen];
		int gqaR = cfg.gqaRatio();
		for (int h = 0; h < NH; h++) {
			int kvHead = h / gqaR;
			int qBase = h * Hd;
			int kBase = kvHead * Hd;
			for (int t = lo; t < seqLen; t++) {
				float dot = 0f;
				int kOff = t * kvDim + kBase;
				for (int d = 0; d < Hd; d++)
					dot += q[qBase + d] * kCacheLayer[kOff + d];
				scores[t] = dot * scale;
			}
			float max = Float.NEGATIVE_INFINITY;
			for (int t = lo; t < seqLen; t++)
				if (scores[t] > max)
					max = scores[t];
			float sum = 0f;
			for (int t = lo; t < seqLen; t++) {
				scores[t] = (float) Math.exp(scores[t] - max);
				sum += scores[t];
			}
			for (int t = lo; t < seqLen; t++) {
				scores[t] /= sum;
				attnW[h][t] = scores[t];
			}
			int outBase = h * Hd;
			for (int t = lo; t < seqLen; t++) {
				int vOff = t * kvDim + kBase;
				float w = scores[t];
				for (int d = 0; d < Hd; d++)
					attnOut[outBase + d] += w * vCacheLayer[vOff + d];
			}
		}

		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, H);
		applyLoraInPlace(loraAdapters, attnProj, li, "wo", attnOut);
		float[] xRes2 = LlamaTransformerHandler.add(x, attnProj);
		float[] xNorm2 = LlamaTransformerHandler.rmsNorm(xRes2, ffnNorm[li], cfg.rmsNormEps());

		int I = cfg.intermediateSize();
		float[][] gateUp = fusedGateUp(li, xNorm2);
		float[] gate = gateUp[0];
		float[] up = gateUp[1];
		applyLoraInPlace(loraAdapters, gate, li, "wgate", xNorm2);
		applyLoraInPlace(loraAdapters, up, li, "wup", xNorm2);
		float[] hidden = new float[I];
		for (int i = 0; i < I; i++)
			hidden[i] = LlamaTransformerHandler.silu(gate[i]) * up[i];

		return new LayerState(x.clone(), xNorm1, qPostRope, attnW, attnOut, xRes2, xNorm2, gate, up, hidden);
	}

	private float[] computeLayerOutput(LayerState st, int li) {
		int H = cfg.hiddenDim();
		float[] ffnOut = LoraResidentWeights.matVec(wDown[li], wDownDev != null ? wDownDev[li] : null, st.hiddenAct(),
				H, cfg.intermediateSize());
		applyLoraInPlace(loraAdapters, ffnOut, li, "wdown", st.hiddenAct());
		return LlamaTransformerHandler.add(st.xRes2(), ffnOut);
	}

	// ── Backward ──────────────────────────────────────────────────────────────

	private float[] backwardLayer(float[] gradOut, int li, int pos, LayerState st, float[] kCacheLayer,
			float[] vCacheLayer, int seqLen) {
		int H = cfg.hiddenDim();
		int I = cfg.intermediateSize();
		int kvDim = cfg.kvDim();
		int NH = cfg.numHeads();
		int NKV = cfg.numKvHeads();
		int Hd = cfg.headDim();
		int gqaR = cfg.gqaRatio();
		int absLayer = li + startLayer;

		// ── FFN residual ─────────────────────────────────────────────────────
		float[] gradXRes2 = gradOut.clone();
		float[] gradFfnOut = gradOut;

		float[] gradHidden = LoraResidentWeights.transposedMatVec(wDown[li],
				wDownDev != null ? wDownDev[li] : null, gradFfnOut, H, I);
		addLoraBackward(gradHidden, absLayer, "wdown", gradFfnOut, st.hiddenAct());

		float[] gradGate = new float[I];
		float[] gradUp = new float[I];
		for (int i = 0; i < I; i++) {
			float g = st.gate()[i];
			float sig = 1f / (1f + (float) Math.exp(-g));
			gradGate[i] = gradHidden[i] * st.up()[i] * sig * (1f + g * (1f - sig));
			gradUp[i] = gradHidden[i] * LlamaTransformerHandler.silu(g);
		}

		// One transpose matVec against the fused [2I,H] tensor.
		float[] gradGateUp = new float[2 * I];
		System.arraycopy(gradGate, 0, gradGateUp, 0, I);
		System.arraycopy(gradUp, 0, gradGateUp, I, I);
		float[] gradXNorm2 = LoraResidentWeights.transposedMatVec(ffnGateUp[li],
				ffnGateUpDev != null ? ffnGateUpDev[li] : null, gradGateUp, 2 * I, H);
		addLoraBackward(gradXNorm2, absLayer, "wgate", gradGate, st.xNorm2());
		addLoraBackward(gradXNorm2, absLayer, "wup", gradUp, st.xNorm2());

		addInPlace(gradXRes2, LoraTrainingMath.rmsNormBackward(st.xRes2(), ffnNorm[li], gradXNorm2, cfg.rmsNormEps()));

		// ── Attention residual ───────────────────────────────────────────────
		float[] gradXIn = gradXRes2.clone();
		float[] gradAttnProj = gradXRes2;

		float[] gradAttnOut = LoraResidentWeights.transposedMatVec(wo[li], woDev != null ? woDev[li] : null,
				gradAttnProj, H, H);
		addLoraBackward(gradAttnOut, absLayer, "wo", gradAttnProj, st.attnOut());

		// ── Attention backward ────────────────────────────────────────────────
		float scale = (float) (1.0 / Math.sqrt(Hd));
		float[] gradQ = new float[H];
		float[] gradK = new float[kvDim];
		float[] gradV = new float[kvDim];

		for (int h = 0; h < NH; h++) {
			int kvHead = h / gqaR;
			int qBase = h * Hd;
			int kBase = kvHead * Hd;
			float[] aw = st.attnW()[h];

			float[] gradAttnOut_h = Arrays.copyOfRange(gradAttnOut, qBase, qBase + Hd);

			for (int d = 0; d < Hd; d++)
				gradV[kBase + d] += aw[pos] * gradAttnOut_h[d];

			float[] dotWithV = new float[seqLen];
			for (int t = 0; t < seqLen; t++) {
				int vOff = t * kvDim + kBase;
				float d2 = 0f;
				for (int d = 0; d < Hd; d++)
					d2 += gradAttnOut_h[d] * vCacheLayer[vOff + d];
				dotWithV[t] = d2;
			}
			float sumDot = 0f;
			for (int t = 0; t < seqLen; t++)
				sumDot += aw[t] * dotWithV[t];
			float[] gradScores = new float[seqLen];
			for (int t = 0; t < seqLen; t++)
				gradScores[t] = aw[t] * (dotWithV[t] - sumDot);

			for (int t = 0; t < seqLen; t++) {
				if (gradScores[t] == 0f)
					continue;
				int kOff = t * kvDim + kBase;
				float gs = gradScores[t] * scale;
				for (int d = 0; d < Hd; d++)
					gradQ[qBase + d] += gs * kCacheLayer[kOff + d];
			}
			float gsPos = gradScores[pos] * scale;
			if (gsPos != 0f) {
				for (int d = 0; d < Hd; d++)
					gradK[kBase + d] += gsPos * st.qPostRope()[qBase + d];
			}
		}

		// NeoX RoPE adjoint (post-RoPE → pre-RoPE)
		Phi3Rope.ropeExtBackward(gradQ, pos, NH, Hd, ropeCfg);
		Phi3Rope.ropeExtBackward(gradK, pos, NKV, Hd, ropeCfg);

		// LoRA branches accumulate against their own logical slice inputs.
		float[] gradXNorm1 = new float[H];
		addLoraBackward(gradXNorm1, absLayer, "wq", gradQ, st.xNorm1());
		addLoraBackward(gradXNorm1, absLayer, "wk", gradK, st.xNorm1());
		addLoraBackward(gradXNorm1, absLayer, "wv", gradV, st.xNorm1());

		// Frozen-projection adjoint: [gradQ, gradK, gradV] concatenated, one transpose on attnQkv.
		float[] gradQkv = new float[H + 2 * kvDim];
		System.arraycopy(gradQ, 0, gradQkv, 0, H);
		System.arraycopy(gradK, 0, gradQkv, H, kvDim);
		System.arraycopy(gradV, 0, gradQkv, H + kvDim, kvDim);
		addInPlace(gradXNorm1, LoraResidentWeights.transposedMatVec(attnQkv[li],
				attnQkvDev != null ? attnQkvDev[li] : null, gradQkv, H + 2 * kvDim, H));

		addInPlace(gradXIn, LoraTrainingMath.rmsNormBackward(st.xIn(), attnNorm[li], gradXNorm1, cfg.rmsNormEps()));
		return gradXIn;
	}

	// ── LoRA helpers ──────────────────────────────────────────────────────────

	@Override
	public void serveAdapters(cab.ml.juno.lora.LoraAdapterCatalog catalog) {
		this.servedAdapters = catalog;
	}

	/** The adapter set the request's forward passes apply: its selection when serving, else the loaded set. */
	private LoraAdapterSet adaptersFor(String requestId) {
		cab.ml.juno.lora.LoraAdapterCatalog c = servedAdapters;
		return c == null ? loraAdapters : c.resolve(LoraRequestSelections.shared().get(requestId));
	}

	private void applyLoraInPlace(LoraAdapterSet set, float[] out, int li, String proj, float[] input) {
		int absLayer = li + startLayer;
		QaLoraAdapter qa = set.getQa(absLayer, proj);
		if (qa != null) {
			float[] delta;
			if (trainCtx.dropoutEnabled()) {
				int projOrd = LoraProjection.fromKey(proj).ordinal();
				delta = qa.forwardTrain(input, trainCtx.dropoutRate(), trainCtx.rootSeed(), trainCtx.optimizerUpdate(),
						trainCtx.chunkOrdinal(), trainTokenPos, absLayer, projOrd);
			} else {
				delta = qa.forward(input);
			}
			for (int i = 0; i < out.length; i++)
				out[i] += delta[i];
			return;
		}
		LoraAdapter lora = set.get(absLayer, proj);
		if (lora == null)
			return;
		float[] delta;
		if (trainCtx.dropoutEnabled()) {
			int projOrd = LoraProjection.fromKey(proj).ordinal();
			delta = lora.forwardTrain(input, trainCtx.dropoutRate(), trainCtx.rootSeed(), trainCtx.optimizerUpdate(),
					trainCtx.chunkOrdinal(), trainTokenPos, absLayer, projOrd);
		} else {
			delta = lora.forward(input);
		}
		for (int i = 0; i < out.length; i++)
			out[i] += delta[i];
	}

	private void addLoraBackward(float[] dest, int absLayer, String proj, float[] gradDelta, float[] input) {
		QaLoraAdapter qa = loraAdapters.getQa(absLayer, proj);
		if (qa != null) {
			float[] g;
			if (trainCtx.dropoutEnabled()) {
				int projOrd = LoraProjection.fromKey(proj).ordinal();
				g = qa.backwardTrain(gradDelta, input, trainCtx.dropoutRate(), trainCtx.rootSeed(),
						trainCtx.optimizerUpdate(), trainCtx.chunkOrdinal(), trainTokenPos, absLayer, projOrd);
			} else {
				g = qa.backward(gradDelta, input);
			}
			addInPlace(dest, g);
			return;
		}
		LoraAdapter lora = loraAdapters.get(absLayer, proj);
		if (lora == null)
			return;
		float[] g;
		if (trainCtx.dropoutEnabled()) {
			int projOrd = LoraProjection.fromKey(proj).ordinal();
			g = lora.backwardTrain(gradDelta, input, trainCtx.dropoutRate(), trainCtx.rootSeed(),
					trainCtx.optimizerUpdate(), trainCtx.chunkOrdinal(), trainTokenPos, absLayer, projOrd);
		} else {
			g = lora.backward(gradDelta, input);
		}
		addInPlace(dest, g);
	}

	// ── Math helpers ──────────────────────────────────────────────────────────

	private float[] gqa(float[] q, KvRows kCache, KvRows vCache, int seqLen, int window) {
		float[] out = new float[cfg.numHeads() * cfg.headDim()];
		// heads on the worker pool, bit-identical to the serial loop
		GqaMath.attendPooled(q, kCache, vCache, seqLen, out, cfg.numHeads(), cfg.headDim(), cfg.gqaRatio(),
				cfg.kvDim(), window);
		return out;
	}

	/** {@link #gqa(float[], KvRows, KvRows, int, int)} over the ephemeral float[] caches. */
	private float[] gqa(float[] q, float[] kCache, float[] vCache, int seqLen, int window) {
		return gqa(q, KvRows.of(kCache, cfg.kvDim()), KvRows.of(vCache, cfg.kvDim()), seqLen, window);
	}

	private static float[] softmaxCopy(float[] logits) {
		float[] out = logits.clone();
		LlamaTransformerHandler.softmax(out, out.length);
		return out;
	}

	private static void addInPlace(float[] dst, float[] src) {
		for (int i = 0; i < dst.length; i++)
			dst[i] += src[i];
	}

	private SessionKvTensor[] newKLayers(String requestId, int L) {
		return kvLayout.newKLayers(requestId, L);
	}

	private SessionKvTensor[] newVLayers(String requestId, int L) {
		return kvLayout.newVLayers(requestId, L);
	}
}
