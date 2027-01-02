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

package cab.ml.juno.coordinator;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.logging.Logger;

import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.kvcache.SharedPrefixOptions;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.sampler.GrammarSession;
import cab.ml.juno.sampler.MinTokenFloor;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatTemplateFormatter;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Core autoregressive generation loop.
 *
 * Implements the 8-step loop from the architecture doc: 1. encode prompt
 * (chatTemplate + tokenizer) 2. check prefix cache 3. forward pass (full
 * prefill or incremental from cache hit) 4. sample next token 5. check EOS /
 * stop tokens 6. decode token piece 7. stream piece to client via TokenConsumer
 * 8. repeat
 *
 * Stateless — one shared instance, called per request on a Virtual Thread. Each
 * call is independent; all state lives on the stack.
 */
public final class GenerationLoop {

	private static final Logger log = Logger.getLogger(GenerationLoop.class.getName());

	/** The adapters each forward key runs with (x_juno_loras); shared with in-process handlers. */
	private final cab.ml.juno.node.LoraRequestSelections loraSelections = cab.ml.juno.node.LoraRequestSelections.shared();
	private final Tokenizer tokenizer;
	private final Sampler sampler;
	private final InferencePipeline pipeline;
	private final KVCacheManager kvCache;
	private final PrefillMode prefillMode;
	private final int prefillBatchSize;
	/** Null when sharing is off. */
	private final SharedPrefixPool sharedPrefixes;
	private final String sharedPrefixSummary;
	/** Set by the LoRA playback launcher; a played adapter's KV is never shared. */
	static final String LORA_PLAY_PROPERTY = "juno.lora.play.path";
	private final SpeculativeDecodeOptions specOptions;
	private final InferencePipeline draftPipeline;

	/**
	 * Construct a generation loop with the default prefill mode ({@link PrefillMode#BATCHED})
	 * and default chunk size ({@link PrefillBatchOptions#DEFAULT_CHUNK_SIZE}).
	 */
	public GenerationLoop(Tokenizer tokenizer, Sampler sampler, InferencePipeline pipeline, KVCacheManager kvCache) {
		this(tokenizer, sampler, pipeline, kvCache, PrefillMode.BATCHED, PrefillBatchOptions.DEFAULT_CHUNK_SIZE);
	}

	/**
	 * Construct a generation loop with an explicit prefill mode and default chunk size.
	 *
	 * @param prefillMode {@link PrefillMode#BATCHED} (default) for windowed GEMM
	 *                    prefill; {@link PrefillMode#SINGLE} for the original
	 *                    sequential one-token loop (escape hatch / bisection).
	 */
	public GenerationLoop(Tokenizer tokenizer, Sampler sampler, InferencePipeline pipeline, KVCacheManager kvCache,
			PrefillMode prefillMode) {
		this(tokenizer, sampler, pipeline, kvCache, prefillMode, PrefillBatchOptions.DEFAULT_CHUNK_SIZE);
	}

	/**
	 * Full constructor with prefill mode and microbatch chunk size. Speculative
	 * decoding defaults to {@link SpeculativeDecodeOptions#disabled()}.
	 *
	 * @param prefillBatchSize max tokens per {@code prefillBatch} call when mode is
	 *                         {@link PrefillMode#BATCHED}; ignored for {@link PrefillMode#SINGLE}
	 */
	public GenerationLoop(Tokenizer tokenizer, Sampler sampler, InferencePipeline pipeline, KVCacheManager kvCache,
			PrefillMode prefillMode, int prefillBatchSize) {
		this(tokenizer, sampler, pipeline, kvCache, prefillMode, prefillBatchSize, SpeculativeDecodeOptions.disabled());
	}

	/**
	 * Full constructor with prefill mode, microbatch chunk size, and speculative
	 * decoding options. No draft model — invalid if {@code specOptions.specType()}
	 * is {@link SpeculativeDecodeOptions.SpecType#DRAFT_SIMPLE}.
	 *
	 * @param prefillBatchSize max tokens per {@code prefillBatch} call when mode is
	 *                         {@link PrefillMode#BATCHED}; ignored for {@link PrefillMode#SINGLE}
	 * @param specOptions      ngram speculative decoding config; {@link SpeculativeDecodeOptions#disabled()}
	 *                         (i.e. {@code --spec-type none}) matches the pre-speculation decode path exactly.
	 *                         Only {@link #generate} (single-request path) honors this — {@link #generateBatch}
	 *                         does not draft/verify yet (a named follow-up).
	 */
	public GenerationLoop(Tokenizer tokenizer, Sampler sampler, InferencePipeline pipeline, KVCacheManager kvCache,
			PrefillMode prefillMode, int prefillBatchSize, SpeculativeDecodeOptions specOptions) {
		this(tokenizer, sampler, pipeline, kvCache, prefillMode, prefillBatchSize, specOptions, null);
	}

	/**
	 * Full constructor including a draft model pipeline for {@code --spec-type
	 * draft-simple}.
	 *
	 * @param draftPipeline a second, independently-loaded pipeline for the draft
	 *                      model; required (non-null) when {@code specOptions.specType()}
	 *                      is {@link SpeculativeDecodeOptions.SpecType#DRAFT_SIMPLE},
	 *                      ignored otherwise. Must report the same {@link InferencePipeline#vocabSize()}
	 *                      as {@code pipeline} — draft and target must share a vocabulary
	 *                      since draft-proposed token ids are compared directly against
	 *                      the target's own sampled ids.
	 * @throws IllegalArgumentException when {@code specOptions.specType() == DRAFT_SIMPLE}
	 *                                  and {@code draftPipeline} is null or its vocab size
	 *                                  does not match {@code pipeline}'s — fail closed rather
	 *                                  than silently comparing incompatible token id spaces.
	 */
	public GenerationLoop(Tokenizer tokenizer, Sampler sampler, InferencePipeline pipeline, KVCacheManager kvCache,
			PrefillMode prefillMode, int prefillBatchSize, SpeculativeDecodeOptions specOptions,
			InferencePipeline draftPipeline) {
		this.tokenizer = tokenizer;
		this.sampler = sampler;
		this.pipeline = pipeline;
		this.kvCache = kvCache;
		this.prefillMode = prefillMode;
		this.prefillBatchSize = prefillBatchSize;
		this.specOptions = specOptions;
		this.draftPipeline = draftPipeline;
		SharedPrefixPool.Setup shared = SharedPrefixPool.open(pipeline, SharedPrefixOptions.fromEnv(),
				cab.ml.juno.node.LoraMmqPolicy.isPlaybackContext());
		this.sharedPrefixes = shared.pool();
		this.sharedPrefixSummary = shared.summary();
		if (specOptions.specType() == SpeculativeDecodeOptions.SpecType.DRAFT_SIMPLE) {
			if (draftPipeline == null) {
				throw new IllegalArgumentException(
						"--spec-type draft-simple requires a loaded --model-draft pipeline");
			}
			if (draftPipeline.vocabSize() != pipeline.vocabSize()) {
				throw new IllegalArgumentException("--model-draft vocabulary size (" + draftPipeline.vocabSize()
						+ ") does not match the target model's vocabulary size (" + pipeline.vocabSize()
						+ ") — draft and target must share the same tokenizer/vocab");
			}
		}
	}

	Tokenizer tokenizer() {
		return tokenizer;
	}

	Sampler sampler() {
		return sampler;
	}

	InferencePipeline pipeline() {
		return pipeline;
	}

	KVCacheManager kvCache() {
		return kvCache;
	}

	/** Whether finished requests' prompts are kept for sharing, and the budget or why not: a startup line. */
	public String sharedPrefixSummary() {
		return sharedPrefixSummary;
	}

	/** Finished requests' prompts that new requests start from; null when sharing is off. */
	SharedPrefixPool sharedPrefixes() {
		return sharedPrefixes;
	}

	PrefillMode prefillMode() {
		return prefillMode;
	}

	/**
	 * The most KV positions a request can write: its prompt, the tokens it may generate, and the draft tokens a
	 * speculative step verifies past the last accepted one. Context shifting keeps positions under the context
	 * limit, which the stages cap at in any case.
	 */
	int kvPositions(int promptTokens, int maxTokens) {
		long n = (long) promptTokens + Math.max(0, maxTokens) + (specOptions.enabled() ? specOptions.ngramM() : 0);
		return (int) Math.max(1, Math.min(n, Integer.MAX_VALUE));
	}

	int prefillBatchSize() {
		return prefillBatchSize;
	}

	/**
	 * Run batched generation for N requests simultaneously.
	 *
	 * One forwardBatch() call per decode step serves all active requests — the GPU
	 * sees a full batch matrix instead of N scalar passes.
	 *
	 * Algorithm (static batching): 1. Encode all prompts and prefill each one in
	 * full (this path never reuses cached prefix KV). 2. Each step: collect
	 * still-active requests, call forwardBatch() once, sample independently per
	 * request, stream tokens, mark finished. 3. Loop until every request has hit
	 * EOS or its own maxTokens.
	 *
	 * Requests finish independently — a short maxTokens request exits early without
	 * stalling others. Streaming consumers receive tokens in real time, step by
	 * step, exactly as in single-request generation.
	 *
	 * @param entries one entry per request (request + consumer pair)
	 * @return one GenerationResult per entry, in the same order
	 */
	public List<GenerationResult> generateBatch(List<BatchEntry> entries) {
		try {
			return generateBatchOnce(entries);
		} catch (RuntimeException | Error e) {
			for (BatchEntry entry : entries)
				releaseAfterFailure(entry.request(), e);
			throw e;
		}
	}

	@SuppressWarnings("unchecked")
	private List<GenerationResult> generateBatchOnce(List<BatchEntry> entries) {
		if (entries.isEmpty())
			return List.of();
		if (entries.size() == 1) {
			// Fast path — skip batch overhead for a single entry
			BatchEntry e = entries.get(0);
			return List.of(generate(e.request(), e.consumer()));
		}

		int n = entries.size();

		// ── Per-request state ─────────────────────────────────────────────────
		String[] requestIds = new String[n];
		int[][] allTokens = new int[n][];
		int[] promptLens = new int[n]; // length of original prompt (before generation)
		int[] startPos = new int[n]; // KV cache offset per request
		int[] maxTokens = new int[n];
		List<Integer>[] generated = new List[n];
		GrowableIntArray[] historyBufs = new GrowableIntArray[n];
		EosOutputFilter[] eosFilters = new EosOutputFilter[n];
		StopSequenceFilter[] stopFilters = new StopSequenceFilter[n];
		SamplingParams[] params = new SamplingParams[n];
		Random[] rngs = new Random[n];
		GrammarSession[] grammars = new GrammarSession[n];
		ReasoningChannel[] channels = new ReasoningChannel[n];
		MinTokenFloor[] floors = new MinTokenFloor[n];
		GenerationResult.StopReason[] reasons = new GenerationResult.StopReason[n];
		ContextWindow[] windows = new ContextWindow[n];
		boolean[] active = new boolean[n];
		Instant[] starts = new Instant[n];

		// ── Step 1: encode all prompts ────────────────────────────────────────
		for (int i = 0; i < n; i++) {
			InferenceRequest req = entries.get(i).request();
			requestIds[i] = req.requestId();
			loraSelections.set(requestIds[i], req.loras());
			starts[i] = Instant.now();

			// modelId is set by the caller (e.g. ConsoleMain via ChatModelType.fromPath)
			// to the canonical type key ("phi3", "tinyllama", "llama3", etc.).
			// ChatTemplateFormatter.forModelType() handles the full lookup including phi3;
			// the previous inline ternary chain omitted phi3 → fell through to ChatML →
			// model saw foreign tokens and generated garbage.
			ChatTemplateFormatter formatter = ChatTemplateFormatter.forModelType(req.modelId());
			String prompt = formatter.format(req.messages());
			int[] promptIds = PromptEncoder.encode(tokenizer, prompt, req.requestId());
			promptIds = ReasoningChannel.openForGrammar(tokenizer, promptIds, req.samplingParams().grammar() != null);
			windows[i] = ContextWindow.open(req, promptIds, tokenizer, pipeline, specOptions);
			promptIds = windows[i].fitPrompt(promptIds);

			// No prefix-cache lookup on this path. Each batched request's pipeline KV is
			// keyed by its own request id and evicted when it finishes, so a trie hit
			// would always point at KV that was written under a different key (another
			// request, or a session) or has since been evicted. Skipping prefill against
			// it would continue from positions this request never wrote. A request starts from
			// another's prompt only through the shared pool (step 1b), which copies the rows.
			startPos[i] = 0;

			allTokens[i] = promptIds.clone();
			promptLens[i] = promptIds.length;
			channels[i] = ReasoningChannel.of(tokenizer, promptIds);
			params[i] = resolveSamplingParams(req.samplingParams());
			floors[i] = minTokenFloor(req.samplingParams());
			maxTokens[i] = params[i].maxTokens();
			rngs[i] = params[i].seed() != null ? new Random(params[i].seed()) : null;
			grammars[i] = GrammarBinding.open(tokenizer, params[i], requestIds[i]);
			// floors[i] is set per request above, not per batch: one request asking for a
			// minimum must not hold another request in the same batch open.
			generated[i] = new ArrayList<>();
			historyBufs[i] = new GrowableIntArray();
			eosFilters[i] = new EosOutputFilter();
			stopFilters[i] = new StopSequenceFilter(params[i].stopStrings());
			reasons[i] = GenerationResult.StopReason.MAX_TOKENS;
			active[i] = true;
		}

		// ── Step 1b: Prefill — populate KV cache for every prompt token ─────────
		// Each request gets its own full prefill: positions 0..promptLen[i]-2
		// so the KV cache is warm before the decode loop starts.
		for (int i = 0; i < n; i++) {
			int[] promptIds = Arrays.copyOfRange(allTokens[i], 0, promptLens[i]);
			if (sharedPrefixes != null)
				startPos[i] = sharedPrefixes.shareInto(requestIds[i], promptIds);
			pipeline.reserveKv(requestIds[i], kvPositions(promptLens[i], maxTokens[i]));
			int windowSize = promptLens[i] - 1 - startPos[i];
			if (windowSize > 0) {
				PrefillChunker.run(pipeline, prefillMode, prefillBatchSize, requestIds[i], promptIds, startPos[i]);
			}
			// Decode step 0 covers position promptLen-1 (last prompt token)
			if (promptLens[i] > 0) {
				startPos[i] = promptLens[i] - 1;
			}
		}

		// ── Steps 2–N: batched decode loop ────────────────────────────────────
		Tokenizer.StreamContext[] streams = new Tokenizer.StreamContext[n];
		for (int i = 0; i < n; i++)
			streams[i] = tokenizer.openStreamContext();

		int globalMaxTokens = 0;
		for (int mt : maxTokens)
			globalMaxTokens = Math.max(globalMaxTokens, mt);

		for (int step = 0; step < globalMaxTokens; step++) {

			// Collect active requests for this step
			List<String> batchIds = new ArrayList<>(n);
			List<int[]> batchToks = new ArrayList<>(n);
			List<Integer> batchPos = new ArrayList<>(n);
			List<Integer> batchIdx = new ArrayList<>(n); // original index

			for (int i = 0; i < n; i++) {
				if (!active[i])
					continue;
				if (generated[i].size() >= maxTokens[i]) {
					active[i] = false;
					continue;
				}
				batchIds.add(requestIds[i]);
				batchToks.add(allTokens[i]);
				batchPos.add(windows[i].place(pipeline, requestIds[i], startPos[i] + generated[i].size(), 1));
				batchIdx.add(i);
			}

			if (batchIds.isEmpty())
				break;

			// One forwardBatch call — the key GPU efficiency gain
			float[][] logitsBatch = pipeline.forwardBatch(batchIds, batchToks, batchPos);

			// Sample + stream for each result independently
			for (int j = 0; j < batchIdx.size(); j++) {
				int i = batchIdx.get(j);
				float[] logits = logitsBatch[j];

				int[] historyArr = historyBufs[i].toTrimmedArray();
				int nextToken = sampler.sample(logits, params[i], historyArr, rngs[i], channels[i].gate(grammars[i]),
						floors[i]);

				if (nextToken == tokenizer.eosTokenId()) {
					eosFilters[i].discardHeld();
					stopFilters[i].discardHeld();
					reasons[i] = GenerationResult.StopReason.EOS_TOKEN;
					active[i] = false;
				} else if (sampler.isStopToken(nextToken, params[i])) {
					eosFilters[i].discardHeld();
					stopFilters[i].discardHeld();
					reasons[i] = GenerationResult.StopReason.STOP_TOKEN;
					active[i] = false;
				} else {
					String piece = streams[i].append(nextToken);
					// reasoning, or one of its tags: never seen by the answer's filters
					boolean reasoned = channels[i].route(nextToken, piece, generated[i].size(), entries.get(i).consumer());
					EosOutputFilter.Outcome eosOut = reasoned ? EosOutputFilter.Outcome.PASS
							: eosFilters[i].accept(piece, !floors[i].holdsOpen(generated[i].size()));
					StopSequenceFilter.Outcome stopOut = reasoned ? StopSequenceFilter.Outcome.PASS
							: stopFilters[i].accept(eosOut.emit());
					if (!stopOut.emit().isEmpty()) {
						entries.get(i).consumer().onToken(stopOut.emit(), nextToken, generated[i].size());
						TokenProducedEvent tpe = new TokenProducedEvent();
						tpe.requestId = requestIds[i];
						tpe.position = generated[i].size();
						tpe.commit();
					}
					if (eosOut.stop()) {
						reasons[i] = GenerationResult.StopReason.EOS_TOKEN;
						active[i] = false;
					} else if (stopOut.stop()) {
						reasons[i] = GenerationResult.StopReason.STOP_TOKEN;
						active[i] = false;
					} else {
						generated[i].add(nextToken);
						historyBufs[i].append(nextToken);
						allTokens[i] = GenerationLoop.appendToken(allTokens[i], nextToken);
						if (generated[i].size() < maxTokens[i] && entries.get(i).consumer().cancelled()) {
							reasons[i] = GenerationResult.StopReason.CANCELLED;
							active[i] = false;
						}
					}
				}
			}
		}

		// ── Build results + cleanup ───────────────────────────────────────────
		List<GenerationResult> results = new ArrayList<>(n);
		for (int i = 0; i < n; i++) {
			reasons[i] = flushHeldText(reasons[i], streams[i], eosFilters[i], stopFilters[i],
					entries.get(i).consumer(), generated[i].size());

			// No cachePrefix call: the KV released just below is the only KV this request
			// ever owned, so any trie entry registered for it would dangle immediately and
			// later be matched by an unrelated request that then skips prefill. The shared
			// pool keeps its own copy of the prompt instead.
			if (sharedPrefixes != null && !windows[i].movedKv())
				sharedPrefixes.retain(requestIds[i], Arrays.copyOf(allTokens[i], promptLens[i]));
			kvCache.evict(requestIds[i]);
			pipeline.evict(requestIds[i]);
			loraSelections.clear(requestIds[i]);

			results.add(new GenerationResult(requestIds[i], stopFilters[i].text(), generated[i], promptLens[i],
					generated[i].size(), reasons[i], Instant.now(), Duration.between(starts[i], Instant.now()),
					channels[i].reasoning()));
		}
		return results;
	}

	/**
	 * Run generation for a single request.
	 *
	 * <h3>Session-aware KV cache</h3> When {@code request.sessionId()} is present
	 * the loop uses the sessionId as the KV key for both the underlying pipeline
	 * and the prefix trie. This means:
	 * <ul>
	 * <li>On turn 1 the full prompt is prefilled and the resulting KV blocks are
	 * stored under the sessionId.</li>
	 * <li>On turn N {@link KVCacheManager#findLongestPrefix} returns the token
	 * count already processed in earlier turns. Prefill starts from that offset, so
	 * no token is ever processed twice.</li>
	 * <li>KV blocks are NOT evicted at the end of each turn — they survive until
	 * the caller explicitly calls {@link #evictSession(String)}.</li>
	 * </ul>
	 *
	 * Stateless requests (no sessionId) behave exactly as before: always prefill
	 * from position 0 and evict immediately on completion.
	 *
	 * @param request  the inference request
	 * @param consumer receives each token piece as it is generated
	 * @return final GenerationResult with full text + stats
	 */
	public GenerationResult generate(InferenceRequest request, TokenConsumer consumer) {
		try {
			return generateOnce(request, consumer);
		} catch (RuntimeException | Error e) {
			releaseAfterFailure(request, e);
			throw e;
		}
	}

	private GenerationResult generateOnce(InferenceRequest request, TokenConsumer consumer) {
		Instant start = Instant.now();

		// ── Step 1: Encode prompt ─────────────────────────────────────────────
		// modelId is the canonical type key set by the caller ("phi3", "tinyllama", …).
		ChatTemplateFormatter formatter = ChatTemplateFormatter.forModelType(request.modelId());
		String prompt = formatter.format(request.messages());
		int[] promptIds = PromptEncoder.encode(tokenizer, prompt, request.requestId());
		promptIds = ReasoningChannel.openForGrammar(tokenizer, promptIds, request.samplingParams().grammar() != null);
		ContextWindow window = ContextWindow.open(request, promptIds, tokenizer, pipeline, specOptions);
		promptIds = window.fitPrompt(promptIds);

		// ── Step 2: Determine prefill start position ──────────────────────────
		// For session requests: consult the prefix cache. The session key is stable
		// across turns, so a hit means those tokens were already processed and their
		// KV blocks still live in the pipeline under the session key. Start the
		// prefill from the matched offset to skip all previously-seen tokens.
		//
		// For stateless requests: always start at 0. There is no stable key so no
		// cache entry was ever written, and the pipeline has no KV blocks to reuse.
		final String kvKey = request.kvCacheKey();
		final boolean hasSession = request.sessionId() != null;
		// The adapters this request's forward passes apply (x_juno_loras). A session's KV from earlier turns
		// was written under the adapters those turns asked for: under other adapters it does not hold this
		// turn's prefix, so it goes and the turn prefills from position 0.
		cab.ml.juno.lora.LoraSelection previousLoras = loraSelections.set(kvKey, request.loras());
		if (hasSession && !previousLoras.key().equals(request.loras().key()))
			dropSessionKv(kvKey);

		int startPos = 0;
		if (hasSession && window.movedKv()) {
			// The prompt was cut to fit the context, so the session's KV from earlier
			// turns no longer lines up with it: start this turn from an empty KV.
			dropSessionKv(kvKey);
		} else if (hasSession) {
			// Only this session's own entry: another session's positions are not under kvKey.
			var prefixMatch = kvCache.findLongestPrefix(promptIds, kvKey);
			if (prefixMatch.isHit()) {
				startPos = prefixMatch.matchedTokens();
				log.info("Prefix cache hit: " + startPos + "/" + promptIds.length + " tokens cached (session=" + kvKey
						+ ")");
			}
		}
		if (startPos == 0 && sharedPrefixes != null) {
			// The session's own entry, if any, no longer describes its KV once shared rows replace it.
			if (hasSession)
				kvCache.invalidatePrefix(kvKey);
			startPos = sharedPrefixes.shareInto(kvKey, promptIds);
			if (startPos > 0)
				log.info("Shared prefix: " + startPos + "/" + promptIds.length + " tokens from an earlier prompt (kvKey="
						+ kvKey + ")");
		}

		// Build working token array (prompt IDs only at first)
		int[] allTokens = promptIds.clone();
		List<Integer> generatedIds = new ArrayList<>();
		GrowableIntArray historyBuf = new GrowableIntArray();
		EosOutputFilter eosFilter = new EosOutputFilter();
		SamplingParams params = resolveSamplingParams(request.samplingParams());
		StopSequenceFilter stopFilter = new StopSequenceFilter(params.stopStrings());
		Random rng = params.seed() != null ? new Random(params.seed()) : null;
		GrammarSession grammar = GrammarBinding.open(tokenizer, params, kvKey);
		ReasoningChannel reasoning = ReasoningChannel.of(tokenizer, promptIds);
		MinTokenFloor floor = minTokenFloor(request.samplingParams());
		GenerationResult.StopReason stopReason = GenerationResult.StopReason.MAX_TOKENS;

		// ── Step 2b: Prefill — populate KV cache for uncached prompt tokens ──
		// Walk positions startPos..promptLen-2, storing KV at each position under
		// kvKey. The last prompt token (position promptLen-1) is left for step 0 of
		// the decode loop so its logits drive the first sampled token. First, tell the
		// stages how far this request can go, so their KV grows toward it.
		pipeline.reserveKv(kvKey, kvPositions(promptIds.length, params.maxTokens()));
		int prefillSteps = promptIds.length - 1 - startPos;
		if (prefillSteps > 0) {
			log.info("Prefill: " + prefillSteps + " steps for prompt of " + promptIds.length + " tokens (kvKey=" + kvKey
					+ "  mode=" + prefillMode + ")");
			consumer.onPrefillStart(promptIds.length);
			long prefillCallStart = System.nanoTime();
			PrefillChunker.run(pipeline, prefillMode, prefillBatchSize, kvKey, promptIds, startPos);
			log.info("Prefill: chunker RETURNED kvKey=" + kvKey + " mode=" + prefillMode + " chunkSize="
					+ prefillBatchSize + " elapsedMs=" + (System.nanoTime() - prefillCallStart) / 1_000_000.0);
			log.info("Prefill complete. Decode starts at position " + (promptIds.length - 1) + " kvKey=" + kvKey);
		}
		// Also when the cache already held the whole prompt: a streamed reply opens here.
		consumer.onPrefillComplete();
		// Advance startPos so the decode loop runs at the correct sequence positions:
		// step 0 → position promptLen-1 (last prompt token, yields first-token logits)
		// step 1 → position promptLen (first generated token)
		// ...
		if (promptIds.length > 0) {
			startPos = promptIds.length - 1;
		}

		// ── Steps 3–8: Autoregressive decode loop ─────────────────────────────
		int maxTokens = params.maxTokens();
		Tokenizer.StreamContext stream = tokenizer.openStreamContext();
		DraftProposer draftProposer = switch (specOptions.specType()) {
			case NONE -> null;
			case NGRAM_SIMPLE -> new NgramDraftCache(specOptions.ngramN());
			case DRAFT_SIMPLE -> {
				String draftKey = kvKey + "#draft";
				draftPipeline.reserveKv(draftKey, kvPositions(promptIds.length, maxTokens));
				yield new DraftModelSession(draftPipeline, draftKey);
			}
		};
		if (draftProposer != null)
			draftProposer.observe(allTokens);
		log.info("Decode: starting loop kvKey=" + kvKey + " maxTokens=" + maxTokens + " startPos=" + startPos
				+ " grammar=" + (grammar != null) + " specType=" + specOptions.specType());

		int step = 0;
		while (step < maxTokens) {
			int[] draft = draftProposer != null
					? draftProposer.propose(allTokens, Math.min(specOptions.ngramM(), maxTokens - step))
					: EMPTY_DRAFT;

			boolean stop;
			if (draft.length > 0) {
				// Verify the whole draft window against the target model in one batched
				// call — logits at every position, not just the last (unlike prefill).
				//
				// Row b's INPUT token must be the token already confirmed to sit at
				// position (startPos+step+b) so the model's own causal KV write there is
				// correct — for b==0 that is allTokens' last (already-committed) token,
				// not draft[0] itself (draft[0] is only a GUESS for the position AFTER
				// it, startPos+step+1). Row b's OUTPUT then predicts draft[b], which is
				// what row b+1 would need as its input if draft[b] turns out accepted.
				// Feeding draft[b] as row b's own input (instead of row b-1's) would
				// silently overwrite the KV entry for an already-committed position with
				// an unverified token's embedding, corrupting every later step's context.
				int[] verifyWindow = new int[draft.length];
				verifyWindow[0] = allTokens[allTokens.length - 1];
				System.arraycopy(draft, 0, verifyWindow, 1, draft.length - 1);
				float[][] verifyLogits = pipeline.verifyDraft(kvKey, verifyWindow,
						window.place(pipeline, kvKey, startPos + step, verifyWindow.length));
				int accepted = 0;
				stop = false;

				for (int d = 0; d < draft.length; d++) {
					int[] historyArr = historyBuf.toTrimmedArray();
					// Sampling exactly once per position, in order, and always emitting its
					// result (whether or not it matches the draft) keeps rng/grammar state —
					// and therefore the emitted token — identical to the non-speculative path.
					int predicted = sampler.sample(verifyLogits[d], params, historyArr, rng, reasoning.gate(grammar), floor);
					boolean matched = predicted == draft[d];
					int emitted = matched ? draft[d] : predicted;

					EmitOutcome outcome = emitToken(emitted, step, kvKey, allTokens, stream, eosFilter, stopFilter,
							consumer, params, floor, generatedIds, historyBuf, reasoning);
					allTokens = outcome.allTokens();
					step++;
					if (matched)
						accepted++;

					if (outcome.stop()) {
						stopReason = outcome.reason();
						stop = true;
						break;
					}
					if (!matched)
						break; // accept the common prefix only; continue from divergence next round
				}

				SpeculationEvent se = new SpeculationEvent();
				se.requestId = kvKey;
				se.draftTokens = draft.length;
				se.acceptedTokens = accepted;
				se.commit();

				// draft.length > 0 implies draftProposer != null (see the ternary above)
				if (draftProposer != null)
					draftProposer.observe(allTokens);
			} else {
				// Fallback: plain single-token decode (also covers --spec-type none).
				float[] logits = pipeline.forward(kvKey, allTokens, window.place(pipeline, kvKey, startPos + step, 1));
				int[] historyArr = historyBuf.toTrimmedArray();
				int nextToken = sampler.sample(logits, params, historyArr, rng, reasoning.gate(grammar), floor);

				EmitOutcome outcome = emitToken(nextToken, step, kvKey, allTokens, stream, eosFilter, stopFilter,
						consumer, params, floor, generatedIds, historyBuf, reasoning);
				allTokens = outcome.allTokens();
				step++;
				stop = outcome.stop();
				if (stop)
					stopReason = outcome.reason();

				if (draftProposer != null)
					draftProposer.observe(allTokens);
			}

			if (stop)
				break;
			// Asked only after a decode step: that step writes the last prompt position, which the session's
			// cached prompt below claims to hold.
			if (step < maxTokens && consumer.cancelled()) {
				stopReason = GenerationResult.StopReason.CANCELLED;
				break;
			}
		}
		log.info("Decode: loop EXITED kvKey=" + kvKey + " tokensGenerated=" + generatedIds.size() + " stopReason="
				+ stopReason);
		if (draftProposer != null)
			draftProposer.close();

		// ── Post-generation: cache or evict ───────────────────────────────────
		if (hasSession && window.movedKv()) {
			// Shifted or cut: the KV no longer holds the prompt's tokens at their
			// positions, so it cannot serve the next turn as a prefix. The next turn
			// starts from an empty KV and is cut to fit in turn.
			dropSessionKv(kvKey);
		} else if (hasSession) {
			// Cache the current formatted prompt token sequence (NOT the generated
			// tokens). The next turn's formatted prompt begins with ALL of the current
			// turn's prompt tokens (the conversation grows monotonically), so
			// findLongestPrefix on turn N+1 will match exactly promptIds.length tokens
			// and skip re-processing them.
			//
			// Caching allTokens would be wrong: generated token IDs do not appear in
			// the next turn's formatted prompt (the assistant text is re-encoded from
			// its string representation at turn N+1, which may produce different IDs due
			// to SimpleTokenizer round-trip behaviour and special-token boundaries). The
			// trie leaf would be unreachable because the paths diverge before reaching
			// it, and findLongestPrefix would return no hit.
			kvCache.cachePrefix(promptIds, promptIds.length, kvKey);
			if (sharedPrefixes != null)
				sharedPrefixes.retain(kvKey, promptIds);
			// Do NOT evict — the pipeline's KV blocks under sessionId must survive
			// until the session ends. Caller is responsible for calling evictSession().
		} else {
			// Stateless request — clean up the pipeline KV immediately.
			// No cachePrefix call: there is no stable key for a future request to match.
			// kvCache.evict() only clears KVCacheManager's cross-node/session-restore
			// level; pipeline.evict() releases each handler's own in-process working
			// KV arrays for this requestId — without it they leak for the life of
			// the process (see ForwardPassHandler.evict javadoc). The shared pool keeps its
			// own copy of the prompt first.
			if (sharedPrefixes != null && !window.movedKv())
				sharedPrefixes.retain(kvKey, promptIds);
			kvCache.evict(kvKey);
			pipeline.evict(kvKey);
			loraSelections.clear(kvKey);
		}

		stopReason = flushHeldText(stopReason, stream, eosFilter, stopFilter, consumer, generatedIds.size());

		GenerationResult result = new GenerationResult(kvKey, stopFilter.text(), generatedIds, promptIds.length,
				generatedIds.size(), stopReason, Instant.now(), Duration.between(start, Instant.now()),
				reasoning.reasoning());
		log.info("generate() RETURNING kvKey=" + kvKey + " stopReason=" + stopReason + " tokensGenerated="
				+ generatedIds.size() + " totalDurationMs=" + result.latency().toMillis() + " textLength="
				+ result.text().length());
		return result;
	}

	/**
	 * Sends the text the filters still hold at the end of a request, unless it was cancelled, and returns why the
	 * request ended: the held text can turn out to be an end marker or a stop string.
	 */
	static GenerationResult.StopReason flushHeldText(GenerationResult.StopReason reason,
			Tokenizer.StreamContext stream, EosOutputFilter eosFilter, StopSequenceFilter stopFilter,
			TokenConsumer consumer, int generated) {
		if (reason == GenerationResult.StopReason.CANCELLED)
			return reason;
		EosOutputFilter.Outcome eos = eosFilter.finish(stream.flush());
		StopSequenceFilter.Outcome stop = stopFilter.finish(eos.emit());
		if (!stop.emit().isEmpty())
			consumer.onToken(stop.emit(), -1, generated);
		return eos.stop() ? GenerationResult.StopReason.EOS_TOKEN
				: stop.stop() ? GenerationResult.StopReason.STOP_TOKEN : reason;
	}

	/**
	 * Adds the ids a request never states but generation must always stop on: the
	 * single-token encodings of its own stop strings, and the vocabulary's chat
	 * turn markers.
	 *
	 * <p>
	 * The turn markers are needed by id, not only as decoded text, because a role
	 * header is usually a control token that decodes to nothing — see
	 * {@link Tokenizer#chatTurnTokenIds()}. Every generation path routes through
	 * here (single request, static batch, and the continuous engine), so all three
	 * stop on the same set.
	 */
	SamplingParams resolveSamplingParams(SamplingParams params) {
		int[] merged = OpenAiAdapter.stopTokenIdsFromStrings(tokenizer, params.stopStrings(), params.stopTokenIds());
		merged = OpenAiAdapter.mergeStopTokenIds(merged, tokenizer.chatTurnTokenIds());
		return params.withStopTokenIds(merged);
	}

	/**
	 * The floor that holds a request open until its {@code minTokens}: it holds
	 * back the model's own end signals - end-of-sequence and the vocabulary's chat
	 * turn markers - but not a turn marker the request itself asked to stop on, by
	 * id or as a single-token stop string, because a caller who asked for a stop
	 * asked for it unconditionally. Takes the request's params as submitted, before
	 * {@link #resolveSamplingParams} merges the turn markers into its stop set.
	 */
	MinTokenFloor minTokenFloor(SamplingParams requested) {
		int[] turnIds = tokenizer.chatTurnTokenIds();
		if (requested.minTokens() <= 0 || turnIds == null || turnIds.length == 0)
			return new MinTokenFloor(tokenizer.eosTokenId(), requested.minTokens());
		int[] callerStops = OpenAiAdapter.stopTokenIdsFromStrings(tokenizer, requested.stopStrings(),
				requested.stopTokenIds());
		int[] held = java.util.Arrays.stream(turnIds)
				.filter(id -> java.util.Arrays.stream(callerStops).noneMatch(c -> c == id)).toArray();
		return new MinTokenFloor(tokenizer.eosTokenId(), held, requested.minTokens());
	}

	/** Collapses newlines/control chars so one log line per decode step stays one line. */
	private static String escapeForLog(String s) {
		return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t");
	}

	/**
	 * Release all KV resources held for a conversation session.
	 *
	 * Evicts KV blocks from both GPU and CPU cache levels and removes the
	 * prefix-trie entry so a later session that begins with the same tokens does
	 * not get a stale hit pointing at freed KV blocks.
	 *
	 * Call this when the user ends a multi-turn session — e.g. when the REPL
	 * receives "exit", or when a REST session times out.
	 *
	 * @param sessionId the sessionId that was passed to
	 *                  {@link InferenceRequest#ofSession}
	 */
	public void evictSession(String sessionId) {
		kvCache.evict(sessionId);
		kvCache.invalidatePrefix(sessionId);
		pipeline.dropKv(sessionId); // reaches remote nodes too, which evict() does not
		loraSelections.clear(sessionId);
	}

	/**
	 * Refuses a request that asks for context shifting (itself or through the server
	 * default) where a shift could not work: a pipeline that cannot shift, draft-model
	 * speculation, or a system prompt filling half the context. Generation checks the
	 * same again; the surfaces call this first so the caller gets a request error
	 * before any work is queued.
	 *
	 * @throws IllegalArgumentException naming why
	 */
	public void requireContextShiftSupported(InferenceRequest request) {
		if (!ContextShiftOptions.enabledFor(request))
			return;
		String prompt = ChatTemplateFormatter.forModelType(request.modelId()).format(request.messages());
		ContextWindow.open(request, tokenizer.encode(prompt), tokenizer, pipeline, specOptions);
	}

	/**
	 * Releases what a request that failed mid-generation holds, as its success path
	 * would have: a stateless request's KV (otherwise held for the life of the
	 * process), and a session's KV when it may have been shifted or cut, since it
	 * may no longer line up with the session's prompt. A session that never opted in
	 * keeps its KV, as before. A failure here is attached to the original one.
	 */
	void releaseAfterFailure(InferenceRequest request, Throwable failure) {
		try {
			String kvKey = request.kvCacheKey();
			if (request.sessionId() == null) {
				kvCache.evict(kvKey);
				pipeline.evict(kvKey);
				loraSelections.clear(kvKey);
			} else if (ContextShiftOptions.enabledFor(request)) {
				dropSessionKv(kvKey);
			}
			if (draftPipeline != null)
				draftPipeline.evict(kvKey + "#draft");
		} catch (RuntimeException e) {
			failure.addSuppressed(e);
		}
	}

	/** Releases a session's KV everywhere and forgets its prefix, keeping the session id usable. */
	private void dropSessionKv(String kvKey) {
		kvCache.evict(kvKey);
		kvCache.invalidatePrefix(kvKey);
		pipeline.evict(kvKey);
	}

	// ── Helpers ───────────────────────────────────────────────────────────────

	private static final int[] EMPTY_DRAFT = new int[0];

	static int[] appendToken(int[] tokens, int newToken) {
		int[] next = new int[tokens.length + 1];
		System.arraycopy(tokens, 0, next, 0, tokens.length);
		next[tokens.length] = newToken;
		return next;
	}

	/** Outcome of {@link #emitToken}: whether to stop, why, and the (possibly grown) token history. */
	private record EmitOutcome(boolean stop, GenerationResult.StopReason reason, int[] allTokens) {
	}

	/**
	 * Applies steps 5–7 of the decode loop to a single already-sampled token: EOS /
	 * stop-token checks by ID, then EOS-output-filter and stop-sequence-filter
	 * streaming, then (if not stopped) appends the token to the running history.
	 *
	 * <p>Shared by both the plain single-token decode path and the speculative
	 * accept/verify path in {@link #generate} — every token this loop ever emits,
	 * drafted or not, goes through exactly this one code path, which is what keeps
	 * the two paths byte-for-byte equivalent for a given token.
	 */
	private EmitOutcome emitToken(int token, int position, String kvKey, int[] allTokens,
			Tokenizer.StreamContext stream, EosOutputFilter eosFilter, StopSequenceFilter stopFilter,
			TokenConsumer consumer, SamplingParams params, MinTokenFloor floor, List<Integer> generatedIds,
			GrowableIntArray historyBuf, ReasoningChannel reasoning) {
		if (token == tokenizer.eosTokenId()) {
			eosFilter.discardHeld();
			stopFilter.discardHeld();
			return new EmitOutcome(true, GenerationResult.StopReason.EOS_TOKEN, allTokens);
		}
		if (sampler.isStopToken(token, params)) {
			eosFilter.discardHeld();
			stopFilter.discardHeld();
			return new EmitOutcome(true, GenerationResult.StopReason.STOP_TOKEN, allTokens);
		}

		String piece = stream.append(token);
		if (reasoning.route(token, piece, position, consumer)) {
			// reasoning, or one of its tags: never seen by the answer's filters
			generatedIds.add(token);
			historyBuf.append(token);
			return new EmitOutcome(false, null, GenerationLoop.appendToken(allTokens, token));
		}
		EosOutputFilter.Outcome eosOut = eosFilter.accept(piece, !floor.holdsOpen(generatedIds.size()));
		StopSequenceFilter.Outcome stopOut = stopFilter.accept(eosOut.emit());
		if (!stopOut.emit().isEmpty()) {
			consumer.onToken(stopOut.emit(), token, position);
			TokenProducedEvent tpe = new TokenProducedEvent();
			tpe.requestId = kvKey;
			tpe.position = position;
			tpe.commit();
		}
		if (eosOut.stop())
			return new EmitOutcome(true, GenerationResult.StopReason.EOS_TOKEN, allTokens);
		if (stopOut.stop())
			return new EmitOutcome(true, GenerationResult.StopReason.STOP_TOKEN, allTokens);

		generatedIds.add(token);
		historyBuf.append(token);
		return new EmitOutcome(false, null, GenerationLoop.appendToken(allTokens, token));
	}
}
