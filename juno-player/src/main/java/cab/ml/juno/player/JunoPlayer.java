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

package cab.ml.juno.player;

import java.io.IOException;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.Flow;

import cab.ml.juno.coordinator.GenerationLoop;
import cab.ml.juno.coordinator.GenerationResult;
import cab.ml.juno.coordinator.InferenceRequest;
import cab.ml.juno.coordinator.PrefillChunkDefaults;
import cab.ml.juno.coordinator.PublisherTokenConsumer;
import cab.ml.juno.coordinator.RequestPriority;
import cab.ml.juno.coordinator.BatchConfig;
import cab.ml.juno.coordinator.InferenceApiServer;
import cab.ml.juno.coordinator.RequestScheduler;
import cab.ml.juno.coordinator.SamplingFieldOptions;
import cab.ml.juno.coordinator.ServeBatchOptions;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.node.CudaAvailability;
import cab.ml.juno.node.RocmAvailability;
import cab.ml.juno.node.CudaMatVec;
import cab.ml.juno.node.ForwardPassHandler;
import cab.ml.juno.node.ForwardPassHandlerLoader;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.GpuContext;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.LocalInferencePipeline;
import cab.ml.juno.node.MatVec;
import cab.ml.juno.node.ShardContext;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.ModelStatus;
import cab.ml.juno.registry.NodeDescriptor;
import cab.ml.juno.registry.NodeStatus;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardMap;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatTemplateFormatter;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.GgufTokenizer;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Facade for single-process Juno inference: loads a GGUF, builds a local pipeline,
 * and exposes chat, embedding, and scheduler access.
 */
public final class JunoPlayer implements AutoCloseable {

	private final String modelId;
	private final SamplingParams samplingParams;
	private final String byteOrder;
	private final Tokenizer tokenizer;
	private final LocalInferencePipeline pipeline;
	private final GenerationLoop loop;
	private final RequestScheduler scheduler;
	private final ModelRegistry modelRegistry;
	private final List<ForwardPassHandler> handlers;
	private final GpuContext gpuContext;
	/** Context-shift choice for every request this player sends; null leaves the server default. */
	private final Boolean contextShift;
	private final cab.ml.juno.coordinator.SessionStore sessions;
	/** Set when the file is a dedicated embedding model; then every generation field is null. */
	private final EncoderModel encoderModel;
	/** Set when the file is a reranker (encoder or decoder); then every generation field is null. */
	private final RerankModel rerankModel;
	/** Limits for logit bias and choices, on this player's calls and on its API server. */
	private final SamplingFieldOptions fieldOptions;
	/** The model's vocabulary size: a biased token id must be below it. */
	private final int vocabSize;

	private JunoPlayer(EncoderModel encoderModel, SamplingParams samplingParams, String byteOrder) {
		this.modelId = encoderModel.modelId();
		this.samplingParams = samplingParams;
		this.byteOrder = byteOrder;
		this.tokenizer = encoderModel.tokenizer();
		this.pipeline = null;
		this.loop = null;
		this.scheduler = null;
		this.modelRegistry = null;
		this.handlers = List.of();
		this.gpuContext = null;
		this.contextShift = null;
		this.sessions = null;
		this.encoderModel = encoderModel;
		this.rerankModel = null;
		this.fieldOptions = SamplingFieldOptions.defaults();
		this.vocabSize = Integer.MAX_VALUE;
	}

	private JunoPlayer(RerankModel rerankModel, SamplingParams samplingParams, String byteOrder) {
		this.modelId = rerankModel.modelId();
		this.samplingParams = samplingParams;
		this.byteOrder = byteOrder;
		this.tokenizer = rerankModel.tokenizer();
		this.pipeline = null;
		this.loop = null;
		this.scheduler = null;
		this.modelRegistry = null;
		this.handlers = List.of();
		this.gpuContext = null;
		this.contextShift = null;
		this.sessions = null;
		this.encoderModel = null;
		this.rerankModel = rerankModel;
		this.fieldOptions = SamplingFieldOptions.defaults();
		this.vocabSize = Integer.MAX_VALUE;
	}

	private JunoPlayer(String modelId, SamplingParams samplingParams, String byteOrder, Tokenizer tokenizer,
			LocalInferencePipeline pipeline, GenerationLoop loop, RequestScheduler scheduler, ModelRegistry registry,
			List<ForwardPassHandler> handlers, GpuContext gpuContext, Boolean contextShift,
			cab.ml.juno.coordinator.SessionStore sessions, SamplingFieldOptions fieldOptions, int vocabSize) {
		this.modelId = modelId;
		this.samplingParams = samplingParams;
		this.byteOrder = byteOrder;
		this.tokenizer = tokenizer;
		this.pipeline = pipeline;
		this.loop = loop;
		this.scheduler = scheduler;
		this.modelRegistry = registry;
		this.handlers = handlers;
		this.gpuContext = gpuContext;
		this.contextShift = contextShift;
		this.sessions = sessions;
		this.encoderModel = null;
		this.rerankModel = null;
		this.fieldOptions = fieldOptions;
		this.vocabSize = vocabSize;
	}

	/** Whether this player holds a dedicated embedding model (generation methods then throw). */
	public boolean isEmbeddingModel() {
		return encoderModel != null;
	}

	/**
	 * @throws UnsupportedOperationException naming the model when it is a dedicated embedding model
	 */
	private void requireGenerative(String what) {
		if (rerankModel != null)
			throw new UnsupportedOperationException(modelId + " is a reranker: it scores query/document pairs and "
					+ "generates no text, so " + what + " is not available. Use rerank(query, documents) or "
					+ "startRerankApiServer(int).");
		if (encoderModel != null)
			throw new UnsupportedOperationException(modelId + " is an embedding model: it generates no text, so "
					+ what + " is not available. Use embed(String) or startEmbeddingApiServer(int).");
	}

	public static Builder builder(Path modelPath) {
		return new Builder(modelPath);
	}

	/** A request for this player's model, with its context-shift choice when one was set. */
	static InferenceRequest request(String modelId, List<ChatMessage> messages, SamplingParams params,
			Boolean contextShift) {
		InferenceRequest req = InferenceRequest.of(modelId, messages, params, RequestPriority.NORMAL);
		return contextShift == null ? req : req.withContextShift(contextShift);
	}

	public GenerationResult chat(List<ChatMessage> messages) {
		return chat(messages, samplingParams);
	}

	/**
	 * One answer with this call's own sampling parameters instead of the
	 * builder's; the builder's stay in force for every other call.
	 *
	 * @throws IllegalArgumentException when the parameters' logit bias names a
	 *                                  token outside the model's vocabulary or
	 *                                  has more entries than
	 *                                  {@link Builder#maxBiasEntries(int)}
	 */
	public GenerationResult chat(List<ChatMessage> messages, SamplingParams params) {
		return chat(messages, params, cab.ml.juno.lora.LoraSelection.NONE);
	}

	/**
	 * One answer with these LoRA adapters, picked by the names given to {@link Builder#loraServe}.
	 *
	 * @throws IllegalArgumentException for a name the player does not serve, or any selection on a player built
	 *                                  without {@code loraServe}
	 */
	public GenerationResult chat(List<ChatMessage> messages, SamplingParams params,
			cab.ml.juno.lora.LoraSelection loras) {
		requireGenerative("chat()");
		requireSamplingFields(params, fieldOptions, vocabSize);
		cab.ml.juno.coordinator.LoraRequestPolicy.check(loras,
				cab.ml.juno.node.LoraRequestSelections.shared().served());
		InferenceRequest req = request(modelId, messages, params, contextShift).withLoras(loras);
		return scheduler.submitAndWait(req);
	}

	/**
	 * Several independent answers to one prompt, in index order. With a seed
	 * {@code s} in {@code params}, answer {@code i} equals
	 * {@code chat(messages, params.withSeed(s + i))}; without one each answer
	 * draws its own randomness. The answers run concurrently (batched up to
	 * {@link Builder#parallel(int)}).
	 *
	 * @throws IllegalArgumentException when {@code n} is below 1 or above
	 *                                  {@link Builder#maxChoices(int)}, or the
	 *                                  logit bias cannot be honoured
	 */
	public List<GenerationResult> choices(List<ChatMessage> messages, int n, SamplingParams params) {
		requireGenerative("choices()");
		requireChoices(n, fieldOptions);
		requireSamplingFields(params, fieldOptions, vocabSize);
		InferenceRequest req = request(modelId, messages, params, contextShift);
		return cab.ml.juno.coordinator.ChoiceFanOut.run(scheduler, cab.ml.juno.coordinator.ChoiceFanOut.requests(req, n));
	}

	static void requireChoices(int n, SamplingFieldOptions options) {
		if (n < 1)
			throw new IllegalArgumentException("n must be >= 1, got " + n);
		if (n > options.maxChoices())
			throw new IllegalArgumentException("n must be at most " + options.maxChoices() + " (maxChoices), got " + n);
	}

	/**
	 * Refuses a logit bias the sampler could not honour, as the REST surfaces do,
	 * rather than skip the ids it cannot apply.
	 */
	static void requireSamplingFields(SamplingParams params, SamplingFieldOptions options, int vocabSize) {
		if (params == null)
			throw new IllegalArgumentException("params must not be null");
		var bias = params.logitBias();
		if (bias.isEmpty())
			return;
		if (!options.logitBiasEnabled())
			throw new IllegalArgumentException("logit bias is turned off for this player (maxBiasEntries 0)");
		if (bias.size() > options.maxBiasEntries())
			throw new IllegalArgumentException("logit bias has " + bias.size() + " entries; this player accepts at most "
					+ options.maxBiasEntries() + " (maxBiasEntries)");
		if (bias.maxTokenId() >= vocabSize)
			throw new IllegalArgumentException("logit bias token id " + bias.maxTokenId()
					+ " is outside the model's vocabulary (size " + vocabSize + ")");
	}

	/**
	 * Stream decoded text pieces as a {@link Flow.Publisher}. Subscribe before any
	 * heavy callers dispatch work; the publisher completes when generation finishes.
	 */
	public Flow.Publisher<String> streamPublisher(List<ChatMessage> messages) {
		requireGenerative("streamPublisher()");
		requireSamplingFields(samplingParams, fieldOptions, vocabSize);
		InferenceRequest req = request(modelId, messages, samplingParams, contextShift);
		PublisherTokenConsumer bridge = new PublisherTokenConsumer();
		scheduler.submit(req, bridge).whenComplete((res, err) -> bridge.finish());
		return bridge.publisher();
	}

	/**
	 * Embedding of the formatted chat prompt: RMS-normalized last-token hidden state
	 * before the LM head (hidden size {@link LlamaConfig#hiddenDim()}).
	 */
	public float[] embed(List<ChatMessage> messages) {
		requireGenerative("embed(List<ChatMessage>) (a chat prompt's last-token state)");
		ChatTemplateFormatter formatter = ChatTemplateFormatter.forModelType(modelId);
		String prompt = formatter.format(messages);
		int[] ids = tokenizer.encode(prompt);
		return pipeline.embedLastToken(UUID.randomUUID().toString(), ids);
	}

	/**
	 * The unit-length embedding of plain text, as {@code POST /v1/embeddings} returns it by default. An embedding
	 * model uses its own pooling and refuses a text longer than its context; a chat model mean-pools its
	 * normalized hidden states over the text's tokens (no chat template).
	 *
	 * @throws IllegalArgumentException when the text is blank, or longer than an embedding model's context
	 */
	public float[] embed(String text) {
		if (rerankModel != null)
			throw new UnsupportedOperationException(modelId + " is a reranker: it produces no embeddings. Use "
					+ "rerank(query, documents).");
		if (text == null || text.isBlank())
			throw new IllegalArgumentException("text must not be blank");
		if (encoderModel != null)
			return encoderModel.embed(text);
		int[] ids = tokenizer.encode(text);
		float[][] hidden = pipeline.embedTokens(UUID.randomUUID().toString(), ids);
		return cab.ml.juno.coordinator.EmbeddingVectors
				.normalize(cab.ml.juno.node.EmbeddingPooling.pool(hidden, cab.ml.juno.node.PoolingMode.MEAN));
	}

	/**
	 * Starts the REST server of an embedding model ({@code POST /v1/embeddings}, the model list, the model store).
	 *
	 * @throws UnsupportedOperationException for a chat model: use {@link #startApiServer(int)}
	 */
	public cab.ml.juno.coordinator.EncoderApiServer startEmbeddingApiServer(int port) {
		if (rerankModel != null)
			throw new UnsupportedOperationException(modelId + " is a reranker: use startRerankApiServer(int)");
		if (encoderModel == null)
			throw new UnsupportedOperationException(modelId + " is a text-generation model: use startApiServer(int)");
		cab.ml.juno.coordinator.EncoderApiServer server = encoderModel.apiServer();
		cab.ml.juno.player.models.ModelStoreRoutes.attach(server);
		server.start(port);
		return server;
	}

	/** The loaded reranker, or null (package-visible for the console's tests). */
	RerankModel rerankModel() {
		return rerankModel;
	}

	/** Whether this player holds a reranker (generation and embedding methods then throw). */
	public boolean isReranker() {
		return rerankModel != null;
	}

	/**
	 * Every document scored against the query by a reranker, highest first (equal scores in input order); each
	 * score is the model's raw relevance logit.
	 *
	 * @throws UnsupportedOperationException when this player does not hold a reranker
	 * @throws IllegalArgumentException      when the query or a document is blank, there are no documents, or a
	 *                                       query/document pair is longer than the model's context
	 */
	public List<RerankModel.Ranked> rerank(String query, List<String> documents) {
		if (rerankModel == null)
			throw new UnsupportedOperationException(modelId + " is not a reranker: rerank(query, documents) needs a "
					+ "cross-encoder model file");
		return rerankModel.rerank(query, documents);
	}

	/**
	 * Starts the REST server of a reranker ({@code POST /v1/rerank}, the model list, the model store).
	 *
	 * @throws UnsupportedOperationException when this player does not hold a reranker
	 */
	public cab.ml.juno.coordinator.RerankApiServer startRerankApiServer(int port) {
		if (rerankModel == null)
			throw new UnsupportedOperationException(modelId + " is not a reranker: use "
					+ (encoderModel != null ? "startEmbeddingApiServer(int)" : "startApiServer(int)"));
		cab.ml.juno.coordinator.RerankApiServer server = rerankModel.apiServer();
		cab.ml.juno.player.models.ModelStoreRoutes.attach(server);
		server.start(port);
		return server;
	}

	public RequestScheduler scheduler() {
		requireGenerative("scheduler()");
		return scheduler;
	}

	public GenerationLoop loop() {
		requireGenerative("loop()");
		return loop;
	}

	public LocalInferencePipeline pipeline() {
		requireGenerative("pipeline()");
		return pipeline;
	}

	public Tokenizer tokenizer() {
		return tokenizer;
	}

	public String modelId() {
		return modelId;
	}

	public ModelRegistry modelRegistry() {
		requireGenerative("modelRegistry()");
		return modelRegistry;
	}

	public SamplingParams samplingParams() {
		return samplingParams;
	}

	public InferenceApiServer startApiServer(int port) {
		requireGenerative("startApiServer(int) (the generation server; use startEmbeddingApiServer(int))");
		InferenceApiServer server = new InferenceApiServer(scheduler, modelRegistry, byteOrder);
		server.setSessionStore(sessions);
		server.setSamplingFieldOptions(fieldOptions);
		cab.ml.juno.player.models.ModelStoreRoutes.attach(server);
		server.start(port);
		return server;
	}

	/**
	 * Session save, restore and delete, in process, over the builder's {@link Builder#sessionDir} (without one, save
	 * and restore are refused); the same store the API server's {@code /v1/sessions} routes use.
	 */
	public cab.ml.juno.coordinator.SessionStore sessions() {
		requireGenerative("sessions()");
		return sessions;
	}

	@Override
	public void close() {
		for (ForwardPassHandler h : handlers)
			h.releaseGpuResources();
		if (gpuContext != null)
			gpuContext.close();
	}

	public static final class Builder {

		private final Path modelPath;
		private int nodeCount = 3;
		private Path loraPlayPath;
		private String loraServe;
		private Path sessionDir;
		private boolean useGpu = true;
		private SamplingParams samplingParams = SamplingParams.defaults();
		private String byteOrder = "BE";
		private Integer parallel = null;
		private Long batchWindowMs = null;
		private Integer prefillBatch = null;
		private Boolean contextShift = null;
		private Integer threads = null;
		private Integer maxBiasEntries = null;
		private Integer maxChoices = null;
		private String choicesStream = null;
		private cab.ml.juno.coordinator.SpeculativeDecodeOptions specOptions =
				cab.ml.juno.coordinator.SpeculativeDecodeOptions.disabled();

		private Builder(Path modelPath) {
			this.modelPath = modelPath;
		}

		public Builder nodeCount(int nodeCount) {
			this.nodeCount = Math.max(1, nodeCount);
			return this;
		}

		/** Directory explicit session saves write to and restores read from ({@code --session-dir}). */
		public Builder sessionDir(Path dir) {
			this.sessionDir = dir;
			return this;
		}

		public Builder loraPlayPath(Path path) {
			this.loraPlayPath = path;
			return this;
		}

		/**
		 * Adapters picked per call ({@code --lora-serve} syntax: {@code name=path[:scale],...}): {@link
		 * #chat(List, SamplingParams, cab.ml.juno.lora.LoraSelection)} names them; a call without a selection runs the
		 * base model plus any {@link #loraPlayPath} adapters. Not with {@link #sessionDir}: a saved session's KV does
		 * not record its adapters.
		 */
		public Builder loraServe(String spec) {
			this.loraServe = spec;
			return this;
		}

		public Builder useGpu(boolean useGpu) {
			this.useGpu = useGpu;
			return this;
		}

		public Builder samplingParams(SamplingParams p) {
			this.samplingParams = p;
			return this;
		}

		public Builder byteOrder(String bo) {
			this.byteOrder = "LE".equalsIgnoreCase(bo) ? "LE" : "BE";
			return this;
		}

		public Builder parallel(int parallel) {
			this.parallel = parallel;
			return this;
		}

		public Builder batchWindowMs(long batchWindowMs) {
			this.batchWindowMs = batchWindowMs;
			return this;
		}

		public Builder prefillBatch(int prefillBatch) {
			this.prefillBatch = prefillBatch;
			return this;
		}

		/** Ngram speculative decoding; {@link cab.ml.juno.coordinator.SpeculativeDecodeOptions#disabled()} (default) matches plain decoding exactly. */
		public Builder speculativeDecode(cab.ml.juno.coordinator.SpeculativeDecodeOptions specOptions) {
			this.specOptions = specOptions;
			return this;
		}

		/**
		 * Context shifting for every request this player sends: {@code true} lets a
		 * request that fills the context continue by dropping its oldest tokens after
		 * the system prompt instead of failing; {@code false} fails it at the limit.
		 * Unset, the process default applies ({@code JUNO_CONTEXT_SHIFT}, off).
		 */
		public Builder contextShift(boolean contextShift) {
			this.contextShift = contextShift;
			return this;
		}

		/**
		 * CPU matmul threads (the {@code --threads} of the launchers). CPU matmuls share
		 * one pool per JVM, so this applies to the whole JVM from {@link #build()} on.
		 * Unset, the JVM's setting stays: {@code -Djuno.threads}, else
		 * {@code JUNO_THREADS}, else every available processor.
		 *
		 * @throws IllegalArgumentException if {@code threads < 1}
		 */
		public Builder threads(int threads) {
			if (threads < 1)
				throw new IllegalArgumentException("threads must be >= 1, got " + threads);
			this.threads = threads;
			return this;
		}

		/**
		 * Most logit bias entries per request ({@code --max-bias-entries}); 0
		 * refuses any bias. Unset: {@code -DJUNO_MAX_BIAS_ENTRIES}, else the
		 * environment variable, else 300.
		 */
		public Builder maxBiasEntries(int maxBiasEntries) {
			this.maxBiasEntries = maxBiasEntries;
			return this;
		}

		/**
		 * Highest number of choices per request ({@code --max-choices}); 1 refuses
		 * more than one. Unset: {@code -DJUNO_MAX_CHOICES}, else the environment
		 * variable, else 16.
		 */
		public Builder maxChoices(int maxChoices) {
			this.maxChoices = maxChoices;
			return this;
		}

		/**
		 * Streaming order of several choices on the API server
		 * ({@code --choices-stream}): {@code interleaved} (default) or
		 * {@code sequential}.
		 */
		public Builder choicesStream(String choicesStream) {
			this.choicesStream = choicesStream;
			return this;
		}

		public JunoPlayer build() throws IOException {
			SamplingFieldOptions fieldOptions = SamplingFieldOptions.resolve(maxBiasEntries, maxChoices, choicesStream);
			System.setProperty("juno.byteOrder", byteOrder);
			if (threads != null)
				cab.ml.juno.node.CpuThreads.setThreads(threads);

			LlamaConfig config;
			Tokenizer tokenizer;
			// The architecture first, so it is the reason given when a file fails more than one check.
			cab.ml.juno.node.ModelFileGate.requireLoadable(modelPath);
			if (cab.ml.juno.node.ModelFileGate.isEncoder(modelPath) || cab.ml.juno.node.Rerankers.isReranker(modelPath)) {
				boolean reranker = cab.ml.juno.node.Rerankers.isReranker(modelPath);
				if (loraPlayPath != null)
					throw new cab.ml.juno.node.UnsupportedModelException(modelPath.getFileName()
							+ (reranker ? " is a reranker" : " is an embedding model (text encoder)")
							+ ": loraPlay applies adapters to text generation and is not supported for it.");
				if (reranker)
					return new JunoPlayer(RerankModel.load(modelPath), samplingParams, byteOrder);
				return new JunoPlayer(EncoderModel.load(modelPath),
						samplingParams, byteOrder);
			}
			try (GgufReader reader = GgufReader.open(modelPath)) {
				config = LlamaConfig.from(reader);
				tokenizer = GgufTokenizer.load(reader);
			}

			long vramPerLayerBytes = estimateVramPerLayer(config.hiddenDim());
			long nodeVramBytes = config.numLayers() * vramPerLayerBytes * 2;

			List<NodeDescriptor> nodes = new ArrayList<>();
			for (int i = 0; i < nodeCount; i++) {
				nodes.add(new NodeDescriptor("node-" + i, "localhost", 9092 + i, nodeVramBytes, nodeVramBytes,
						NodeStatus.READY, 1.0, Instant.now(), Instant.now()));
			}

			ShardMap shardMap = ShardPlanner.create().plan("model", config.numLayers(), vramPerLayerBytes, nodes);

			LoraAdapterSet playAdapters = null;
			if (loraPlayPath != null) {
				playAdapters = LoraAdapterSet.load(loraPlayPath);
				// adapter playback, as the CLI's --lora-play: on a GPU the packed weights, as loraServe plays them;
				// shared prompt prefixes off (process-wide, as the CLI)
				System.setProperty(cab.ml.juno.node.LoraMmqPolicy.PLAY_PATH_PROPERTY, loraPlayPath.toString());
			}
			cab.ml.juno.lora.LoraAdapterCatalog served = null;
			if (loraServe != null) {
				if (sessionDir != null)
					throw new IllegalArgumentException("loraServe cannot be combined with sessionDir: a saved session's "
							+ "KV does not record which adapters wrote it");
				served = cab.ml.juno.lora.LoraAdapterCatalog.load(playAdapters, loraServe);
				// shared prompt prefixes and session prefix reuse follow LoRA playback (process-wide, as the CLI)
				System.setProperty(cab.ml.juno.node.LoraMmqPolicy.SERVE_PROPERTY, loraServe);
				if (playAdapters == null)
					playAdapters = LoraAdapterSet.none();
			}

			List<ForwardPassHandler> handlers = new ArrayList<>();
			GpuContext gpuCtx = prepareGpuContext(useGpu);
			MatVec sharedBackend = (gpuCtx != null) ? gpuCtx.createMatVec() : ForwardPassHandlerLoader.selectBackend();
			for (var assignment : shardMap.assignments()) {
				var context = ShardContext.from(assignment, config.vocabSize(), config.hiddenDim(), config.numHeads());
				handlers.add(ForwardPassHandlerLoader.load(modelPath, context, sharedBackend, playAdapters));
			}
			if (served != null) {
				for (ForwardPassHandler h : handlers) {
					if (!(h instanceof cab.ml.juno.node.LoraServingHandler s))
						throw new IllegalStateException("loraServe: the handler for this model cannot play adapters per "
								+ "request (" + h.getClass().getSimpleName() + ")");
					s.serveAdapters(served);
				}
				cab.ml.juno.node.LoraRequestSelections.shared().serve(served.names());
			}

			var pipeline = LocalInferencePipeline.from(shardMap, new ArrayList<>(handlers), config.vocabSize(),
					config.hiddenDim(), config.numHeads());
			var kvCache = new KVCacheManager(new GpuKVCache(512L * 1024 * 1024), new CpuKVCache(4096));
			var schedule = cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv();
			int chunkSize = PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.EMBEDDED, prefillBatch,
					schedule.mode() == cab.ml.juno.kvcache.ServeScheduleOptions.Mode.STATIC, gpuCtx, handlers);
			var loop = new GenerationLoop(tokenizer, Sampler.create(), pipeline, kvCache,
					cab.ml.juno.coordinator.PrefillMode.BATCHED, chunkSize, specOptions);
			BatchConfig batch = ServeBatchOptions.resolve(parallel, batchWindowMs).toBatchConfig();
			if (schedule.mode() == cab.ml.juno.kvcache.ServeScheduleOptions.Mode.CONTINUOUS)
				batch = cab.ml.juno.coordinator.ServeSchedulePolicy.runningSetConfig(batch);
			if (LoraPlaybackBatchNotice.applies(playAdapters != null, batch.isBatchingEnabled()))
				java.util.logging.Logger.getLogger(JunoPlayer.class.getName()).warning(LoraPlaybackBatchNotice.TEXT);
			var scheduler = new RequestScheduler(1000, loop, batch, schedule);

			String filename = modelPath.getFileName().toString();
			String inferenceModelId = ChatModelType.fromPath(modelPath.toString());

			ModelRegistry registry = new ModelRegistry(ShardPlanner.create());
			long vramPerLayer = 4L * config.hiddenDim() * config.hiddenDim() * 2;
			QuantizationType quant = LlamaConfig.fromFilename(filename);
			ModelDescriptor descriptor = new ModelDescriptor(filename, config.architecture(), config.numLayers(),
					config.hiddenDim(), config.vocabSize(), config.numHeads(), vramPerLayer, quant,
					modelPath.toAbsolutePath().toString(), ModelStatus.LOADED, Instant.now());
			registry.putLoaded(descriptor);

			cab.ml.juno.coordinator.SessionStore sessions = sessionDir == null
					? cab.ml.juno.coordinator.SessionStore.withoutDirectory(scheduler)
					: new cab.ml.juno.coordinator.SessionStore(scheduler, sessionDir,
							cab.ml.juno.coordinator.SessionStore.Identity.of(modelPath,
									loraPlayPath != null ? loraPlayPath.toString() : null));
			return new JunoPlayer(inferenceModelId, samplingParams, byteOrder, tokenizer, pipeline, loop, scheduler,
					registry, List.copyOf(handlers), gpuCtx, contextShift, sessions, fieldOptions, config.vocabSize());
		}

		private static long estimateVramPerLayer(int hiddenDim) {
			long params = 4L * hiddenDim * hiddenDim;
			return (long) (params * 2.0);
		}

		private static GpuContext prepareGpuContext(boolean useGpu) {
			boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
			if (!useGpu || !gpuAvailable)
				return null;
			int dev = Math.max(0, Integer.getInteger("juno.cuda.device", 0));
			int devCount = CudaAvailability.isAvailable()
				? CudaAvailability.deviceCount() : RocmAvailability.deviceCount();
			if (dev >= devCount)
				return null;
			return GpuContext.shared(dev);
		}
	}
}
