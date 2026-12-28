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
import cab.ml.juno.kvcache.KvSessionStamp;
import cab.ml.juno.kvcache.PagedKvArena;
import cab.ml.juno.kvcache.SessionKvLayout;
import cab.ml.juno.kvcache.SessionKvTensor;
import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraTrainContext;
import cab.ml.juno.lora.QaLoraAdapter;

/**
 * Qwen3 dense LoRA training and playback handler.
 *
 * <p>Mirrors {@link LoraTrainableHandler} but supports Qwen3-specific layout
 * details: {@code qDim} may exceed {@code hiddenDim}, per-head Q/K RMS norms
 * applied before RoPE, and either standard adjacent-pair RoPE or YaRN scaling
 * ({@link Qwen3Rope}). MoE and grouped-expert routing are out of scope; use
 * {@link LoraTrainingHandlerFactory} to reject the {@code qwen3moe} arch.
 *
 * <p>When the MatVec backend is a {@link GpuMatVec}, dense projections are
 * uploaded via {@link LoraResidentWeights}: expanded for training (forward and
 * transpose), as plain inference holds them for playback.
 */
public final class Qwen3LoraTrainableHandler implements LoraTrainingHandler, LoraServingHandler {

	private static final Logger log = Logger.getLogger(Qwen3LoraTrainableHandler.class.getName());

	private record LayerState(
			float[] xIn,             // [H]
			float[] xNorm1,          // [H]
			float[] qPreNorm,        // pre-norm Q (matVec + LoRA) [qDim]
			float[] kPreNorm,        // pre-norm K [kvDim]
			float[] qPostNorm,       // after per-head rmsNorm [qDim]
			float[] kPostNorm,       // after per-head rmsNorm [kvDim]
			float[] qPostRope,       // after RoPE [qDim]
			float[][] attnW,         // [numHeads][seqLen]
			float[] attnOut,         // [qDim]
			float[] xRes2,           // xIn + attnProj [H]
			float[] xNorm2,          // [H]
			float[] gate,            // [I]
			float[] up,              // [I]
			float[] hiddenAct        // silu(gate)*up [I]
	) {
	}

	// ── Frozen weights ────────────────────────────────────────────────────────

	private final Qwen3Config cfg;
	/** Per local layer: its attention window ({@link SlidingWindow}), 0 for none. */
	private final int[] layerWindows;
	private final int startLayer, endLayer;
	private final boolean hasEmbeddings, hasOutputProj;

	private final float[] tokenEmbd;
	private final float[] outputNorm;
	private final float[] outputProj;

	private final float[][] attnNorm; // [L][H]
	private final float[][] qNorm;    // [L][headDim]
	private final float[][] kNorm;    // [L][headDim]
	private final float[][] ffnNorm;  // [L][H]

	private final GgufReader.QuantizedTensor[] attnQ;   // [qDim, H]
	private final GgufReader.QuantizedTensor[] attnK;   // [kvDim, H]
	private final GgufReader.QuantizedTensor[] attnV;   // [kvDim, H]
	private final GgufReader.QuantizedTensor[] wo;      // [H, qDim]
	private final GgufReader.QuantizedTensor[] ffnGate; // [I, H]
	private final GgufReader.QuantizedTensor[] ffnUp;   // [I, H]
	private final GgufReader.QuantizedTensor[] wDown;   // [H, I]

	private LoraResidentWeights.UploadSlot[] attnQDev;
	private LoraResidentWeights.UploadSlot[] attnKDev;
	private LoraResidentWeights.UploadSlot[] attnVDev;
	private LoraResidentWeights.UploadSlot[] woDev;
	private LoraResidentWeights.UploadSlot[] ffnGateDev;
	private LoraResidentWeights.UploadSlot[] ffnUpDev;
	private LoraResidentWeights.UploadSlot[] wDownDev;
	private ResidentWeightMatrix outputProjDev;

	private final LoraAdapterSet loraAdapters;
	/** With {@code --lora-serve}: the adapters picked per request; null = every request plays loraAdapters. */
	private volatile cab.ml.juno.lora.LoraAdapterCatalog servedAdapters;
	private LoraTrainContext trainCtx = LoraTrainContext.disabled();
	private int trainTokenPos;

	private final Map<String, SessionKvTensor[]> kvCacheK = new ConcurrentHashMap<>();
	private final Map<String, SessionKvTensor[]> kvCacheV = new ConcurrentHashMap<>();
	private final SessionKvLayout kvLayout;

	// ── Factory ───────────────────────────────────────────────────────────────

	public static Qwen3LoraTrainableHandler load(Path modelPath, ShardContext context, LoraAdapterSet adapters)
			throws IOException {
		return load(modelPath, context, adapters, ForwardPassHandlerLoader.selectLoraBackend());
	}

	/**
	 * Load a Qwen3 shard with LoRA adapters. GPU backends upload dense projections
	 * via {@link LoraResidentWeights}; CPU keeps quantised matmul.
	 */
	public static Qwen3LoraTrainableHandler load(Path modelPath, ShardContext context, LoraAdapterSet adapters,
			MatVec backend) throws IOException {
		log.info("Loading Qwen3 LoRA handler: layers " + context.startLayer() + "-" + context.endLayer()
				+ "  adapters=" + adapters.size() + "  backend=" + backend.getClass().getSimpleName()
				+ "  file=" + modelPath);
		try (GgufReader r = GgufReader.open(modelPath)) {
			Qwen3Config cfg = Qwen3Config.from(r);
			LoraModelLayout layout = LoraModelLayout.qwen3(cfg);
			LoraInitializer.validate(adapters, layout);
			return new Qwen3LoraTrainableHandler(r, cfg, context, adapters, backend);
		}
	}

	private Qwen3LoraTrainableHandler(GgufReader r, Qwen3Config cfg, ShardContext ctx, LoraAdapterSet adapters,
			MatVec backend) throws IOException {
		this.cfg = cfg;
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
		int headDim = cfg.headDim();

		this.tokenEmbd = hasEmbeddings ? r.tensor("token_embd.weight") : null;
		this.outputNorm = hasOutputProj ? r.tensor("output_norm.weight") : null;
		this.outputProj = hasOutputProj ? loadOutputProjection(r) : null;

		attnNorm = new float[L][];
		qNorm = new float[L][];
		kNorm = new float[L][];
		ffnNorm = new float[L][];
		attnQ = new GgufReader.QuantizedTensor[L];
		attnK = new GgufReader.QuantizedTensor[L];
		attnV = new GgufReader.QuantizedTensor[L];
		wo = new GgufReader.QuantizedTensor[L];
		ffnGate = new GgufReader.QuantizedTensor[L];
		ffnUp = new GgufReader.QuantizedTensor[L];
		wDown = new GgufReader.QuantizedTensor[L];

		for (int li = 0; li < L; li++) {
			int i = li + startLayer;
			attnNorm[li] = r.tensor("blk." + i + ".attn_norm.weight");
			qNorm[li] = r.tensor("blk." + i + ".attn_q_norm.weight");
			kNorm[li] = r.tensor("blk." + i + ".attn_k_norm.weight");
			ffnNorm[li] = r.tensor("blk." + i + ".ffn_norm.weight");
			if (qNorm[li].length != headDim || kNorm[li].length != headDim)
				throw new IOException(
						"Layer " + i + ": qNorm/kNorm length must equal headDim=" + headDim);

			attnQ[li] = r.tensorRaw("blk." + i + ".attn_q.weight");
			attnK[li] = r.tensorRaw("blk." + i + ".attn_k.weight");
			attnV[li] = r.tensorRaw("blk." + i + ".attn_v.weight");
			wo[li] = r.tensorRaw("blk." + i + ".attn_output.weight");
			ffnGate[li] = r.tensorRaw("blk." + i + ".ffn_gate.weight");
			ffnUp[li] = r.tensorRaw("blk." + i + ".ffn_up.weight");
			wDown[li] = r.tensorRaw("blk." + i + ".ffn_down.weight");
		}

		attnQDev = attnKDev = attnVDev = woDev = ffnGateDev = ffnUpDev = wDownDev = null;
		outputProjDev = null;
		if (backend instanceof GpuMatVec gpu)
			uploadResidentWeights(gpu, r, L);
	}

	private void uploadResidentWeights(GpuMatVec gpu, GgufReader r, int L) {
		boolean packed = LoraMmqPolicy.enabledForPlayback(gpu);
		ExpandedWeightsNotice.announceLoraPlayback("Qwen3 LoRA", r, gpu, false);
		int H = cfg.hiddenDim();
		int qDim = cfg.qDim();
		int kvDim = cfg.kvDim();
		int I = cfg.intermediateSize();
		LoraResidentWeights.UploadSlot[] qD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] kD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] vD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] woD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] gateD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] upD = new LoraResidentWeights.UploadSlot[L];
		LoraResidentWeights.UploadSlot[] downD = new LoraResidentWeights.UploadSlot[L];
		ResidentWeightMatrix[] outHolder = new ResidentWeightMatrix[1];
		Runnable closer = () -> {
			LoraResidentWeights.closeSlots(qD);
			LoraResidentWeights.closeSlots(kD);
			LoraResidentWeights.closeSlots(vD);
			LoraResidentWeights.closeSlots(woD);
			LoraResidentWeights.closeSlots(gateD);
			LoraResidentWeights.closeSlots(upD);
			LoraResidentWeights.closeSlots(downD);
			LoraResidentWeights.closeQuietly(outHolder[0]);
			outHolder[0] = null;
		};
		Runnable attempt = () -> {
			if (packed)
				log.info(MmqOptions.ENABLED_NOTICE + " (mmq=" + MmqOptions.fromEnv().policyLabel() + ", LoRA playback)");
			String form = (packed ? "packed, else " : "")
					+ (LoraResidentWeights.expandedBytes(gpu) == Short.BYTES ? "FP16" : "FP32");
			log.info("Qwen3 LoRA: uploading projection weights to GPU (" + form + ")…");
			for (int li = 0; li < L; li++) {
				qD[li] = LoraResidentWeights.uploadSlot(gpu, attnQ[li], qDim, H, packed);
				kD[li] = LoraResidentWeights.uploadSlot(gpu, attnK[li], kvDim, H, packed);
				vD[li] = LoraResidentWeights.uploadSlot(gpu, attnV[li], kvDim, H, packed);
				woD[li] = LoraResidentWeights.uploadSlot(gpu, wo[li], H, qDim, packed);
				gateD[li] = LoraResidentWeights.uploadSlot(gpu, ffnGate[li], I, H, packed);
				upD[li] = LoraResidentWeights.uploadSlot(gpu, ffnUp[li], I, H, packed);
				downD[li] = LoraResidentWeights.uploadSlot(gpu, wDown[li], H, I, packed);
			}
			if (outputProj != null)
				log.info("Qwen3 LoRA: output projection kept on CPU (dense LM head)");
			this.attnQDev = qD;
			this.attnKDev = kD;
			this.attnVDev = vD;
			this.woDev = woD;
			this.ffnGateDev = gateD;
			this.ffnUpDev = upD;
			this.wDownDev = downD;
			this.outputProjDev = outHolder[0];
			log.info("Qwen3 LoRA: GPU weight upload complete (" + form + ").");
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

		evt.handlerType = "qwen3-lora";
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
	public void shiftKv(String requestId, int seqLen, int keep, int discard) {
		HandlerContextShift.shiftHost(kvCacheK, kvCacheV, requestId, seqLen, keep, discard,
				Qwen3Rope.shift(cfg.headDim(), cfg.rope()), cfg.numKvHeads());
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
		return HandlerKvSnapshot.save("Qwen3 LoRA", kvCacheK, kvCacheV, requestId, stamp, file);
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
		LoraResidentWeights.closeSlots(attnQDev);
		LoraResidentWeights.closeSlots(attnKDev);
		LoraResidentWeights.closeSlots(attnVDev);
		LoraResidentWeights.closeSlots(woDev);
		LoraResidentWeights.closeSlots(ffnGateDev);
		LoraResidentWeights.closeSlots(ffnUpDev);
		LoraResidentWeights.closeSlots(wDownDev);
		LoraResidentWeights.closeQuietly(outputProjDev);
		attnQDev = attnKDev = attnVDev = woDev = ffnGateDev = ffnUpDev = wDownDev = null;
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
		int qDim = cfg.qDim();
		int kvDim = cfg.kvDim();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[] q = LoraResidentWeights.matVec(attnQ[li], attnQDev != null ? attnQDev[li] : null, xNorm1, qDim, H);
		float[] k = LoraResidentWeights.matVec(attnK[li], attnKDev != null ? attnKDev[li] : null, xNorm1, kvDim, H);
		float[] v = LoraResidentWeights.matVec(attnV[li], attnVDev != null ? attnVDev[li] : null, xNorm1, kvDim, H);

		applyLoraInPlace(set, q, li, "wq", xNorm1);
		applyLoraInPlace(set, k, li, "wk", xNorm1);
		applyLoraInPlace(set, v, li, "wv", xNorm1);

		Qwen3TransformerHandler.rmsNormPerHead(q, qNorm[li], cfg.numHeads(), cfg.headDim(), cfg.rmsNormEps());
		Qwen3TransformerHandler.rmsNormPerHead(k, kNorm[li], cfg.numKvHeads(), cfg.headDim(), cfg.rmsNormEps());

		Qwen3Rope.apply(q, pos, cfg.numHeads(), cfg.headDim(), cfg.rope());
		Qwen3Rope.apply(k, pos, cfg.numKvHeads(), cfg.headDim(), cfg.rope());

		kCacheLayer.writeToken(pos, k);
		vCacheLayer.writeToken(pos, v);

		int seqLen = pos + 1;
		KvRows kView = kCacheLayer.attentionRows(seqLen);
		KvRows vView = vCacheLayer.attentionRows(seqLen);
		float[] attnOut = Qwen3TransformerHandler.gqa(cfg, q, kView, vView, seqLen, layerWindows[li]);
		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, qDim);
		applyLoraInPlace(set, attnProj, li, "wo", attnOut);
		float[] x2 = LlamaTransformerHandler.add(x, attnProj);

		float[] xNorm2 = LlamaTransformerHandler.rmsNorm(x2, ffnNorm[li], cfg.rmsNormEps());
		float[] ffnOut = ffn(set, xNorm2, li);
		return LlamaTransformerHandler.add(x2, ffnOut);
	}

	/** Ephemeral float[] KV buffers (evaluateLoss / local teacher forcing). */
	private float[] inferenceLayer(LoraAdapterSet set, float[] x, int li, int pos, float[] kCacheLayer, float[] vCacheLayer) {
		int H = cfg.hiddenDim();
		int qDim = cfg.qDim();
		int kvDim = cfg.kvDim();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[] q = LoraResidentWeights.matVec(attnQ[li], attnQDev != null ? attnQDev[li] : null, xNorm1, qDim, H);
		float[] k = LoraResidentWeights.matVec(attnK[li], attnKDev != null ? attnKDev[li] : null, xNorm1, kvDim, H);
		float[] v = LoraResidentWeights.matVec(attnV[li], attnVDev != null ? attnVDev[li] : null, xNorm1, kvDim, H);

		applyLoraInPlace(set, q, li, "wq", xNorm1);
		applyLoraInPlace(set, k, li, "wk", xNorm1);
		applyLoraInPlace(set, v, li, "wv", xNorm1);

		Qwen3TransformerHandler.rmsNormPerHead(q, qNorm[li], cfg.numHeads(), cfg.headDim(), cfg.rmsNormEps());
		Qwen3TransformerHandler.rmsNormPerHead(k, kNorm[li], cfg.numKvHeads(), cfg.headDim(), cfg.rmsNormEps());

		Qwen3Rope.apply(q, pos, cfg.numHeads(), cfg.headDim(), cfg.rope());
		Qwen3Rope.apply(k, pos, cfg.numKvHeads(), cfg.headDim(), cfg.rope());

		System.arraycopy(k, 0, kCacheLayer, pos * kvDim, kvDim);
		System.arraycopy(v, 0, vCacheLayer, pos * kvDim, kvDim);

		float[] attnOut = Qwen3TransformerHandler.gqa(cfg, q, kCacheLayer, vCacheLayer, pos + 1, layerWindows[li]);
		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, qDim);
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
		float[] gate = LoraResidentWeights.matVec(ffnGate[li], ffnGateDev != null ? ffnGateDev[li] : null, xNorm2, I,
				H);
		float[] up = LoraResidentWeights.matVec(ffnUp[li], ffnUpDev != null ? ffnUpDev[li] : null, xNorm2, I, H);
		applyLoraInPlace(set, gate, li, "wgate", xNorm2);
		applyLoraInPlace(set, up, li, "wup", xNorm2);
		float[] hidden = new float[I];
		for (int i = 0; i < I; i++)
			hidden[i] = LlamaTransformerHandler.silu(gate[i]) * up[i];
		float[] down = LoraResidentWeights.matVec(wDown[li], wDownDev != null ? wDownDev[li] : null, hidden, H, I);
		applyLoraInPlace(set, down, li, "wdown", hidden);
		return down;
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
		return LoraModelLayout.qwen3(cfg);
	}

	public Qwen3Config config() {
		return cfg;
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
		int qDim = cfg.qDim();
		int kvDim = cfg.kvDim();
		int NH = cfg.numHeads();
		int NKV = cfg.numKvHeads();
		int Hd = cfg.headDim();
		int gqaR = cfg.gqaRatio();

		float[] xNorm1 = LlamaTransformerHandler.rmsNorm(x, attnNorm[li], cfg.rmsNormEps());

		float[] q = LoraResidentWeights.matVec(attnQ[li], attnQDev != null ? attnQDev[li] : null, xNorm1, qDim, H);
		float[] k = LoraResidentWeights.matVec(attnK[li], attnKDev != null ? attnKDev[li] : null, xNorm1, kvDim, H);
		float[] v = LoraResidentWeights.matVec(attnV[li], attnVDev != null ? attnVDev[li] : null, xNorm1, kvDim, H);

		applyLoraInPlace(loraAdapters, q, li, "wq", xNorm1);
		applyLoraInPlace(loraAdapters, k, li, "wk", xNorm1);
		applyLoraInPlace(loraAdapters, v, li, "wv", xNorm1);

		float[] qPreNorm = q.clone();
		float[] kPreNorm = k.clone();

		Qwen3TransformerHandler.rmsNormPerHead(q, qNorm[li], NH, Hd, cfg.rmsNormEps());
		Qwen3TransformerHandler.rmsNormPerHead(k, kNorm[li], NKV, Hd, cfg.rmsNormEps());
		float[] qPostNorm = q.clone();
		float[] kPostNorm = k.clone();

		Qwen3Rope.apply(q, pos, NH, Hd, cfg.rope());
		Qwen3Rope.apply(k, pos, NKV, Hd, cfg.rope());
		float[] qPostRope = q.clone();

		System.arraycopy(k, 0, kCacheLayer, pos * kvDim, kvDim);
		System.arraycopy(v, 0, vCacheLayer, pos * kvDim, kvDim);

		int seqLen = pos + 1;
		float scale = (float) (1.0 / Math.sqrt(Hd));
		float[] attnOut = new float[qDim];
		float[][] attnW = new float[NH][seqLen];
		// Rows before the layer's window keep weight 0, so backward sends them no gradient.
		int lo = GqaMath.firstKey(seqLen, layerWindows[li]);
		float[] scores = new float[seqLen];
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

		float[] attnProj = LoraResidentWeights.matVec(wo[li], woDev != null ? woDev[li] : null, attnOut, H, qDim);
		applyLoraInPlace(loraAdapters, attnProj, li, "wo", attnOut);
		float[] xRes2 = LlamaTransformerHandler.add(x, attnProj);
		float[] xNorm2 = LlamaTransformerHandler.rmsNorm(xRes2, ffnNorm[li], cfg.rmsNormEps());

		int I = cfg.intermediateSize();
		float[] gate = LoraResidentWeights.matVec(ffnGate[li], ffnGateDev != null ? ffnGateDev[li] : null, xNorm2, I,
				H);
		float[] up = LoraResidentWeights.matVec(ffnUp[li], ffnUpDev != null ? ffnUpDev[li] : null, xNorm2, I, H);
		applyLoraInPlace(loraAdapters, gate, li, "wgate", xNorm2);
		applyLoraInPlace(loraAdapters, up, li, "wup", xNorm2);
		float[] hidden = new float[I];
		for (int i = 0; i < I; i++)
			hidden[i] = LlamaTransformerHandler.silu(gate[i]) * up[i];

		return new LayerState(x.clone(), xNorm1, qPreNorm, kPreNorm, qPostNorm, kPostNorm, qPostRope, attnW, attnOut,
				xRes2, xNorm2, gate, up, hidden);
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
		int qDim = cfg.qDim();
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

		float[] gradXNorm2 = add(
				LoraResidentWeights.transposedMatVec(ffnGate[li], ffnGateDev != null ? ffnGateDev[li] : null, gradGate,
						I, H),
				LoraResidentWeights.transposedMatVec(ffnUp[li], ffnUpDev != null ? ffnUpDev[li] : null, gradUp, I, H));
		addLoraBackward(gradXNorm2, absLayer, "wgate", gradGate, st.xNorm2());
		addLoraBackward(gradXNorm2, absLayer, "wup", gradUp, st.xNorm2());

		addInPlace(gradXRes2, LoraTrainingMath.rmsNormBackward(st.xRes2(), ffnNorm[li], gradXNorm2, cfg.rmsNormEps()));

		// ── Attention residual ───────────────────────────────────────────────
		float[] gradXIn = gradXRes2.clone();
		float[] gradAttnProj = gradXRes2;

		float[] gradAttnOut = LoraResidentWeights.transposedMatVec(wo[li], woDev != null ? woDev[li] : null,
				gradAttnProj, H, qDim);
		addLoraBackward(gradAttnOut, absLayer, "wo", gradAttnProj, st.attnOut());

		// ── Attention backward ────────────────────────────────────────────────
		float scale = (float) (1.0 / Math.sqrt(Hd));
		float[] gradQPostRope = new float[qDim];
		float[] gradK = new float[kvDim]; // gradient at current position only (truncated BPTT)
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
					gradQPostRope[qBase + d] += gs * kCacheLayer[kOff + d];
			}
			float gsPos = gradScores[pos] * scale;
			if (gsPos != 0f) {
				for (int d = 0; d < Hd; d++)
					gradK[kBase + d] += gsPos * st.qPostRope()[qBase + d];
			}
		}

		Qwen3Rope.applyBackward(gradQPostRope, pos, NH, Hd, cfg.rope());
		Qwen3Rope.applyBackward(gradK, pos, NKV, Hd, cfg.rope());

		// Per-head RMS norm adjoint for Q and K.
		float[] gradQ = LoraTrainingMath.perHeadRmsNormBackward(st.qPreNorm(), qNorm[li], gradQPostRope, NH, Hd,
				cfg.rmsNormEps());
		float[] gradKPre = LoraTrainingMath.perHeadRmsNormBackward(st.kPreNorm(), kNorm[li], gradK, NKV, Hd,
				cfg.rmsNormEps());

		float[] gradXNorm1 = LoraResidentWeights.transposedMatVec(attnQ[li],
				attnQDev != null ? attnQDev[li] : null, gradQ, qDim, H);
		addLoraBackward(gradXNorm1, absLayer, "wq", gradQ, st.xNorm1());

		float[] gradXNorm1_k = LoraResidentWeights.transposedMatVec(attnK[li],
				attnKDev != null ? attnKDev[li] : null, gradKPre, kvDim, H);
		addLoraBackward(gradXNorm1_k, absLayer, "wk", gradKPre, st.xNorm1());
		addInPlace(gradXNorm1, gradXNorm1_k);

		float[] gradXNorm1_v = LoraResidentWeights.transposedMatVec(attnV[li],
				attnVDev != null ? attnVDev[li] : null, gradV, kvDim, H);
		addLoraBackward(gradXNorm1_v, absLayer, "wv", gradV, st.xNorm1());
		addInPlace(gradXNorm1, gradXNorm1_v);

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

	private static float[] softmaxCopy(float[] logits) {
		float[] out = logits.clone();
		LlamaTransformerHandler.softmax(out, out.length);
		return out;
	}

	private static float[] add(float[] a, float[] b) {
		float[] out = new float[a.length];
		for (int i = 0; i < a.length; i++)
			out[i] = a[i] + b[i];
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
