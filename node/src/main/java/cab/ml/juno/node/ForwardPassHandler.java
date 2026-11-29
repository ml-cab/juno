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
import java.util.Optional;

import cab.ml.juno.kvcache.DenseKvTensor;
import cab.ml.juno.kvcache.KvSessionFileException;
import cab.ml.juno.kvcache.KvSessionStamp;
import cab.ml.juno.kvcache.PagedKvArena;

/**
 * Executes the transformer forward pass for this node's assigned layers.
 *
 * Implementations: CyclicForwardPassHandler — deterministic fake, used in tests
 * + integration tests LlamaTransformerHandler
 *
 * Thread-safe — may be called concurrently for different requests in a batch.
 */
public interface ForwardPassHandler {

	/**
	 * Execute this node's forward pass.
	 *
	 * @param request input (token IDs for first node, activations for others)
	 * @param context this node's shard assignment and model metadata
	 * @return ForwardResult with activations (intermediate) or logits (last node)
	 */
	ForwardResult forward(ForwardRequest request, ShardContext context);

	/** Whether this handler is ready to serve (shard loaded, GPU initialized). */
	boolean isReady();

	/**
	 * Number of positions a request may occupy on this handler: positions
	 * {@code [0, contextLimit())}. The KV cap by default; lower where the model
	 * itself refuses later positions (Phi-3.5 with its long-context factors held
	 * back). A caller that opted in to context shifting shifts before reaching it.
	 */
	default int contextLimit() {
		return DenseKvTensor.MAX_SEQ_LEN;
	}

	/**
	 * Context shift for one request: of the {@code seqLen} positions written, drop
	 * {@code [keep, keep + discard)} and move the rest down by {@code discard},
	 * re-rotating their cached keys for the new positions, so the request continues
	 * at position {@code seqLen - discard} as if it had only ever seen the kept
	 * tokens. Covers host KV, its device mirror and any copy held by the KV
	 * adapter. Handlers that cannot do this fail closed.
	 *
	 * @throws UnsupportedOperationException when this handler has no context shift
	 * @throws IllegalStateException         when the request holds no KV here
	 */
	default void shiftKv(String requestId, int seqLen, int keep, int discard) {
		throw new UnsupportedOperationException(getClass().getSimpleName() + " does not support context shift");
	}

	/**
	 * Frees GPU-resident weight buffers ({@link DeviceHalfMatrix}, {@link DeviceFloatMatrix}, …)
	 * held by this handler. Safe to call multiple times; default implementation is a no-op.
	 *
	 * <p>Call before discarding a handler (e.g. shard unload or reload) so VRAM is returned
	 * promptly instead of waiting for GC/finalizers.
	 */
	default void releaseGpuResources() {
		// no-op — LlamaTransformerHandler, Phi3TransformerHandler, etc. override when needed
	}

	/**
	 * Whether this handler runs attention on the GPU-resident attention kernel
	 * ({@code --gpu-attention}). A handler that does not override this never runs it;
	 * {@link GpuAttentionSupport} names those architectures and says so at startup.
	 */
	default boolean gpuAttentionActive() {
		return false;
	}

	/**
	 * Whether this handler runs its prefill windows through the prefill-window device
	 * region: the layer's norms, matmuls, SwiGLU and residual adds on the GPU with
	 * the activations kept on the device between them. A handler that does not
	 * override this runs its window on the host between device matmuls, or on the CPU.
	 */
	default boolean prefillRegionActive() {
		return false;
	}

	/**
	 * Whether a decode step of several requests runs in the device-resident batch
	 * region ({@link ResidentBatchDecode}); a handler that does not override this
	 * keeps the host-driven batch.
	 */
	default boolean batchDecodeRegionActive() {
		return false;
	}

	/**
	 * Device bytes this handler's prefill-window region holds for a window of
	 * {@code rows} rows that starts the prompt; 0 when its prefill windows do not run
	 * on the region. The adaptive prefill chunk adds this up over every shard on the
	 * device, since each shard keeps its own window.
	 */
	default long prefillWindowDeviceBytes(int rows) {
		return 0L;
	}

	/**
	 * Device bytes this handler keeps free for one request's GPU-attention KV mirror
	 * to grow into; 0 when it allocates no mirror or keeps no reserve for it. The
	 * adaptive prefill chunk subtracts this, summed over every shard on the device,
	 * before sizing the window, so a wide window does not take the mirror's memory.
	 */
	default long kvMirrorReserveDeviceBytes() {
		return 0L;
	}

	/**
	 * RMS-normalized final hidden state at the current position, immediately before
	 * the LM head. Only the shard that owns the output projection returns a value;
	 * intermediate shards return empty.
	 *
	 * <p>
	 * Runs the same layer stack as {@link #forward} for this position (including KV
	 * updates). Callers must not invoke both for the same position unless intentional.
	 */
	default Optional<float[]> lastRmsHiddenForEmbedding(ForwardRequest request, ShardContext context) {
		return Optional.empty();
	}

	/**
	 * Look up the raw embedding-table row for a single token ID.
	 *
	 * <p>Only meaningful on the node that owns the embedding table
	 * ({@code ShardContext#hasEmbeddings()} true). Exists so decorators that
	 * intercept the embedding step for <em>some</em> token positions — e.g. a
	 * vision-aware wrapper that splices in patch vectors at image-token
	 * positions — can still get the real text embedding for every other
	 * position, instead of falling back to a placeholder value.
	 *
	 * @throws UnsupportedOperationException if this handler does not own an
	 *         embedding table (default implementation)
	 */
	default float[] embedToken(int tokenId) {
		throw new UnsupportedOperationException(
				getClass().getSimpleName() + " does not implement embedToken() (no embedding table on this shard)");
	}

	/**
	 * Execute a batched forward pass over a contiguous window of new prompt tokens.
	 *
	 * <p>This is the prefill batching entry point: instead of calling
	 * {@link #forward} once per token (which re-traverses all weight matrices for
	 * each token independently), this method processes the entire window in a single
	 * call, allowing implementations to issue one GEMM per weight matrix per layer
	 * rather than {@code windowSize} GEMVs.
	 *
	 * <p><b>Correctness-preserving default</b>: loops {@code windowSize} times
	 * through the existing single-token {@link #forward} path, reusing today's
	 * exact code. Any handler that does not override this keeps working, just
	 * without the speedup — mirrors the existing
	 * {@link cab.ml.juno.node.InferencePipeline#forwardBatch} pattern (serial
	 * default, real implementations override).
	 *
	 * <p>For intermediate nodes the result carries all window activations flattened
	 * as {@code float[windowSize * hiddenDim]}. For the final node only the
	 * last-position logits are returned ({@code float[vocabSize]}); every
	 * intermediate logit is discarded, matching the prefill contract.
	 *
	 * @param request carries the new token IDs (first node) or flattened
	 *                activations from the previous node (subsequent nodes)
	 * @param context this node's shard assignment and model metadata
	 * @return per-window activations (intermediate) or last-position logits (final)
	 */
	default BatchForwardResult forwardBatch(BatchForwardRequest request, ShardContext context) {
		int W = request.windowSize();
		int H = context.hiddenDim();
		long totalNanos = 0;
		float[][] allActivations = context.hasOutputProjection() ? null : new float[W][];

		for (int b = 0; b < W; b++) {
			ForwardRequest singleReq;
			if (request.isFirstNode()) {
				singleReq = ForwardRequest.withTokens(request.requestId(),
						new int[]{ request.tokenIds()[b] }, request.startPosition() + b);
			} else {
				float[] row = new float[H];
				System.arraycopy(request.activations(), b * H, row, 0, H);
				singleReq = ForwardRequest.withActivations(request.requestId(), row,
						request.startPosition() + b);
			}
			ForwardResult res = forward(singleReq, context);
			totalNanos += res.computeNanos();

			if (res.isFinalNode()) {
				// Only the last-position logits are needed for prefill
				if (b == W - 1) {
					return new BatchForwardResult(request.requestId(), null, res.logits(), W, totalNanos);
				}
				// Earlier positions: logits discarded, continue loop
			} else {
				if (allActivations != null) {
					allActivations[b] = res.activations();
				}
			}
		}

		// Intermediate node: flatten all window activations
		float[] flat = new float[W * H];
		for (int b = 0; b < W; b++) {
			System.arraycopy(allActivations[b], 0, flat, b * H, H);
		}
		return new BatchForwardResult(request.requestId(), flat, null, W, totalNanos);
	}

	/**
	 * Execute a batched forward pass over a contiguous window of speculatively
	 * <b>drafted</b> tokens, returning logits at <em>every</em> position instead of
	 * only the last — the primitive speculative decoding needs to verify each
	 * drafted token against what this model would have produced on its own.
	 *
	 * <p>Sibling to {@link #forwardBatch}, which exists for prefill and discards all
	 * but the last position's logits because prefill has no draft to check. Reuses
	 * the same {@link BatchForwardRequest} shape (a contiguous token/activation
	 * window) since the input side is identical; only the output needs every
	 * position kept.
	 *
	 * <p><b>Correctness-preserving default</b>: loops {@code windowSize} times
	 * through the existing single-token {@link #forward} path, collecting every
	 * position's logits/activations instead of discarding intermediates — mirrors
	 * {@link #forwardBatch}'s own default-serial-loop pattern. Any handler that does
	 * not override this stays correct, just without the one-GEMM-per-layer speedup.
	 *
	 * @param request carries the draft window: new token IDs (first node) or
	 *                flattened activations from the previous node (subsequent nodes)
	 * @param context this node's shard assignment and model metadata
	 * @return per-window activations (intermediate) or per-position logits (final)
	 */
	default VerifyBatchResult forwardVerify(BatchForwardRequest request, ShardContext context) {
		int W = request.windowSize();
		int H = context.hiddenDim();
		long totalNanos = 0;
		boolean finalNode = context.hasOutputProjection();
		float[][] allActivations = finalNode ? null : new float[W][];
		float[] logitsFlat = null;
		int vocabSize = -1;

		for (int b = 0; b < W; b++) {
			ForwardRequest singleReq;
			if (request.isFirstNode()) {
				singleReq = ForwardRequest.withTokens(request.requestId(),
						new int[]{ request.tokenIds()[b] }, request.startPosition() + b);
			} else {
				float[] row = new float[H];
				System.arraycopy(request.activations(), b * H, row, 0, H);
				singleReq = ForwardRequest.withActivations(request.requestId(), row,
						request.startPosition() + b);
			}
			ForwardResult res = forward(singleReq, context);
			totalNanos += res.computeNanos();

			if (res.isFinalNode()) {
				float[] rowLogits = res.logits();
				if (logitsFlat == null) {
					vocabSize = rowLogits.length;
					logitsFlat = new float[W * vocabSize];
				}
				System.arraycopy(rowLogits, 0, logitsFlat, b * vocabSize, vocabSize);
			} else if (allActivations != null) {
				allActivations[b] = res.activations();
			}
		}

		if (finalNode) {
			return new VerifyBatchResult(request.requestId(), null, logitsFlat, W, totalNanos);
		}

		float[] flat = new float[W * H];
		for (int b = 0; b < W; b++) {
			System.arraycopy(allActivations[b], 0, flat, b * H, H);
		}
		return new VerifyBatchResult(request.requestId(), flat, null, W, totalNanos);
	}

	/**
	 * Batched decode across N independent requests — one token per request at
	 * that request's KV position. Default loops {@link #forward} serially.
	 */
	default MultiDecodeForwardResult forwardMultiDecode(MultiDecodeForwardRequest request,
			ShardContext context) {
		int N = request.batchSize();
		int H = context.hiddenDim();
		long totalNanos = 0;

		if (context.hasOutputProjection()) {
			float[][] logits = new float[N][];
			for (int i = 0; i < N; i++) {
				ForwardRequest single = toSingleDecodeRequest(request, i, H);
				ForwardResult res = forward(single, context);
				totalNanos += res.computeNanos();
				logits[i] = res.logits();
			}
			return new MultiDecodeForwardResult(logits, null, N, totalNanos);
		}

		float[] flat = new float[N * H];
		for (int i = 0; i < N; i++) {
			ForwardRequest single = toSingleDecodeRequest(request, i, H);
			ForwardResult res = forward(single, context);
			totalNanos += res.computeNanos();
			System.arraycopy(res.activations(), 0, flat, i * H, H);
		}
		return new MultiDecodeForwardResult(null, flat, N, totalNanos);
	}

	private static ForwardRequest toSingleDecodeRequest(MultiDecodeForwardRequest request, int index, int hiddenDim) {
		String requestId = request.requestIds().get(index);
		int pos = request.startPositions()[index];
		if (request.isFirstNode()) {
			return ForwardRequest.withTokens(requestId, new int[] { request.tokenIds()[index] }, pos);
		}
		float[] row = new float[hiddenDim];
		System.arraycopy(request.activations(), index * hiddenDim, row, 0, hiddenDim);
		return ForwardRequest.withActivations(requestId, row, pos);
	}

	/**
	 * Release any per-request KV cache state this handler is holding for
	 * {@code requestId} — e.g. the in-process working arrays a transformer
	 * handler grows during prefill/decode (distinct from
	 * {@link cab.ml.juno.kvcache.KVCacheManager}'s cross-node/session-restore
	 * level, which the coordinator evicts separately).
	 *
	 * <p><b>Correctness-preserving default</b>: no-op. A handler with no
	 * per-request state (e.g. a stub used in tests) does not need to override
	 * this. Stateful handlers ({@link LlamaTransformerHandler},
	 * {@link Phi2TransformerHandler}, {@link Phi3TransformerHandler},
	 * {@link Qwen3TransformerHandler}, {@link Qwen3MoeTransformerHandler}) all
	 * override it to remove {@code requestId}'s entry from their working KV
	 * maps — without this, a stateless (no-session) request's KV arrays are
	 * never freed for the lifetime of the process, since nothing else holds a
	 * reference to them once {@link InferencePipeline#forward} returns.
	 */
	default void evict(String requestId) {
	}

	/**
	 * The most positions request {@code requestId} can write (its prompt plus the tokens it may generate), given once
	 * per request before its prefill and again on a later turn of a session: a dense host KV grows toward it instead
	 * of doubling past it. Paged host KV, which grows a page at a time, is unaffected.
	 *
	 * <p><b>Correctness-preserving default</b>: no-op, for a handler that keeps no host KV; a wrapper passes it on.
	 */
	default void reserveKv(String requestId, int positions) {
	}

	/** Heap bytes this handler's host KV holds for {@code requestId}, K and V; 0 when it holds none. */
	default long hostKvBytes(String requestId) {
		return 0;
	}

	/**
	 * Starts {@code toId}'s KV from positions {@code [0, len)} of {@code fromId}'s, as if {@code toId} had computed
	 * them itself, so its prefill can begin at {@code len}. Whatever {@code toId} held before is released. Returns
	 * false, changing nothing, where this handler cannot: the caller then prefills {@code toId} in full.
	 * {@code fromId}'s KV must not be written meanwhile.
	 *
	 * <p>Default: false, so a handler that does not override it is never handed a prefix it did not compute.
	 */
	default boolean shareKvPrefix(String fromId, String toId, int len) {
		return false;
	}

	/** Whether {@link #shareKvPrefix} can succeed on this handler; false by default. */
	default boolean supportsKvPrefixSharing() {
		return false;
	}

	/**
	 * Writes positions {@code [0, stamp.positions())} of {@code requestId}'s host KV, every layer this handler holds,
	 * to {@code file} ({@link cab.ml.juno.kvcache.KvSessionFile}), replacing it. The request must not be written
	 * meanwhile.
	 *
	 * @return the file's size in bytes
	 * @throws KvSessionFileException {@link KvSessionFileException.Reason#UNSUPPORTED} by default (a handler that
	 *                                keeps no KV it can save), {@link KvSessionFileException.Reason#REFUSED} where
	 *                                this request's KV may not be saved
	 */
	default long saveKv(String requestId, KvSessionStamp stamp, Path file) throws IOException {
		throw new KvSessionFileException(KvSessionFileException.Reason.UNSUPPORTED,
				getClass().getSimpleName() + " keeps no KV it can save");
	}

	/**
	 * Replaces {@code requestId}'s KV with what {@link #saveKv} wrote to {@code file}, after checking the file holds
	 * exactly this handler's KV for {@code stamp}, so the request continues at position {@code stamp.positions()} as
	 * the saved one would have. On any failure the request holds no KV here.
	 *
	 * @return the file's size in bytes
	 * @throws KvSessionFileException {@link KvSessionFileException.Reason#UNSUPPORTED} by default; otherwise as
	 *                                {@link cab.ml.juno.kvcache.KvSessionFile#read} and
	 *                                {@link KvSessionFileException.Reason#REFUSED} where the restored rows could not
	 *                                equal the saved session's
	 */
	default long restoreKv(String requestId, KvSessionStamp stamp, Path file) throws IOException {
		throw new KvSessionFileException(KvSessionFileException.Reason.UNSUPPORTED,
				getClass().getSimpleName() + " keeps no KV it can restore");
	}

	/** Host KV bytes one position takes across this handler's layers, K and V; 0 when unknown. */
	default long hostKvBytesPerToken() {
		return 0;
	}

	/**
	 * The page arena this handler's paged host KV comes from (continuous schedule), for the KV page figures the
	 * health endpoint reports; null when its KV is dense or it keeps none.
	 */
	default PagedKvArena pagedKvArena() {
		return null;
	}
}
