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

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.logging.Logger;

import jdk.jfr.Recording;
import jdk.jfr.RecordingState;
import cab.ml.juno.metrics.JunoJfrSettings;
import cab.ml.juno.metrics.MetricsMain;

import cab.ml.juno.coordinator.AiDisclosure;
import cab.ml.juno.coordinator.GenerationLoop;
import cab.ml.juno.coordinator.GenerationResult;
import cab.ml.juno.health.HealthMain;
import cab.ml.juno.health.HealthReporter;
import cab.ml.juno.health.HealthThresholds;
import cab.ml.juno.coordinator.InferenceRequest;
import cab.ml.juno.coordinator.RequestPriority;
import cab.ml.juno.coordinator.TokenConsumer;
import cab.ml.juno.health.HealthReporter;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.lora.LoraAdamOptimizer;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.metrics.MetricsMain;
import cab.ml.juno.node.ActivationDtype;
import cab.ml.juno.node.CudaAvailability;
import cab.ml.juno.node.RocmAvailability;
import cab.ml.juno.node.ForwardPassHandler;
import cab.ml.juno.node.CudaMatVec;
import cab.ml.juno.node.MatVec;
import cab.ml.juno.node.ForwardPassHandlerLoader;
import cab.ml.juno.node.DoraInitializer;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.GpuContext;
import cab.ml.juno.node.GpuLayerOffload;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.node.MmqOptions;
import cab.ml.juno.node.PoolingMode;
import cab.ml.juno.coordinator.BatchConfig;
import cab.ml.juno.coordinator.PrefillBatchOptions;
import cab.ml.juno.coordinator.PrefillChunkDefaults;
import cab.ml.juno.coordinator.ServeBatchOptions;

import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.LocalInferencePipeline;
import cab.ml.juno.lora.LoraAdamOptimizer;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraGradients;
import cab.ml.juno.node.LoraCheckpointEvent;
import cab.ml.juno.node.LoraGradientBatch;
import cab.ml.juno.node.LoraGradientResult;
import cab.ml.juno.node.LoraInitializer;
import cab.ml.juno.node.LoraMetricsIdentity;
import cab.ml.juno.node.LoraPlaybackEvent;
import cab.ml.juno.node.LoraProjection;
import cab.ml.juno.node.LoraTrainEvent;
import cab.ml.juno.node.LoraTrainingHandler;
import cab.ml.juno.node.LoraTrainingHandlerFactory;
import cab.ml.juno.node.MatVec;
import cab.ml.juno.node.QaLoraInitializer;
import cab.ml.juno.node.ShardContext;
import cab.ml.juno.registry.ModelDescriptor;
import cab.ml.juno.registry.ModelRegistry;
import cab.ml.juno.registry.ModelStatus;
import cab.ml.juno.registry.ParallelismType;
import cab.ml.juno.registry.QuantizationType;
import cab.ml.juno.registry.ShardAssignment;
import cab.ml.juno.registry.ShardMap;
import cab.ml.juno.registry.ShardPlanner;
import cab.ml.juno.sampler.GbnfGrammar;
import cab.ml.juno.sampler.JsonSchemaToGbnf;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatTemplate;
import cab.ml.juno.tokenizer.EmbeddedChatTemplateRegistry;
import cab.ml.juno.tokenizer.GgufChatTemplateResolver;
import cab.ml.juno.tokenizer.GgufTokenizer;
import cab.ml.juno.tokenizer.Tokenizer;
import cab.ml.juno.vision.LlavaHandlerFactory;
import jdk.jfr.Recording;
import jdk.jfr.RecordingState;

/**
 * Interactive REPL that runs a model using the Juno engine.
 *
 * Can operate in three modes: - cluster mode (default): forks 3 node JVMs (as
 * before) - local mode (--local): runs all nodes in-process, no child JVMs -
 * lora mode (--lora): runs a single in-process node with LoRA fine-tuning
 *
 * LoRA persistence: adapters are saved to a separate .lora file, NOT packed
 * into the GGUF. This keeps the base model untouched and lets you swap adapters
 * freely. Use /merge-hint in the REPL to see how to bake weights in.
 *
 * Command-line arguments: --model-path PATH Path to GGUF file (required)
 * --mmproj-path PATH Separate mmproj GGUF holding the CLIP vision encoder
 * (required for /v1/vision/chat on real LLaVA/Qwen-VL/SmolVLM releases) --cpu
 * Force computation on CPU --dtype FLOAT32|FLOAT16 Activation wire format
 * (default: FLOAT16) --max-tokens N Max generated tokens (default: 200)
 * --temperature F Sampling temperature (default: 0.7) --local Use in-process
 * nodes instead of forking --nodes N Number of in-process nodes (default: 3)
 * --lora Enable LoRA fine-tuning mode (forces --local --nodes 1) --lora-path
 * PATH .lora checkpoint file (default: <model>.lora) --lora-rank N LoRA rank
 * (default: 8) --lora-alpha F LoRA alpha scaling (default: same as rank)
 * --lora-lr F Adam learning rate for LoRA (default: 1e-4) --lora-max-iters N
 * Max training passes per /train (default: 50) --verbose Show more logging
 * --help Show this help
 */
public final class ConsoleMain {

	@SuppressWarnings("unused")
	private static final Logger log = Logger.getLogger(ConsoleMain.class.getName());

	/**
	 * Configures java.util.logging verbosity for this JVM.
	 *
	 * Must be called from {@link #main(String[])} AFTER {@link #parseArgs(String[])}
	 * has run, never from a static initializer. A static initializer executes at
	 * class-load time, which is before main()'s body — including before
	 * parseArgs() has parsed --verbose and before JUNO_VERBOSE would be set as a
	 * system property — so it would always observe verbose=false regardless of
	 * the CLI flag. That ordering bug previously made --verbose a no-op in
	 * --local mode (single in-process JVM), while cluster mode happened to work
	 * because verbosity there is read by {@link ClusterHarness} at fork time,
	 * well after parseArgs() has already run.
	 */
	/**
	 * Says on the console when this launch cannot run a GPU path it asked for, or
	 * that applies by default: an explicit --gpu-residency on where it will not run (LoRA training
	 * or playback, the CPU backend, an architecture without the device region), and
	 * GPU attention where it will not run (a handler that computes on the CPU, a
	 * backend without the kernel, an explicit on with the CPU backend); and which weights
	 * the GPU holds expanded, larger than in the file. Library
	 * logging is off unless --verbose, so the handlers' own once-logged notices would
	 * not reach the user.
	 */
	private static void printGpuPathNotices() {
		boolean lora = loraMode || loraPlayback();
		String architecture = null;
		String expanded = null;
		int headDim = 0;
		if (modelPath != null && java.nio.file.Files.isRegularFile(java.nio.file.Path.of(modelPath))) {
			try (cab.ml.juno.node.GgufReader r = cab.ml.juno.node.GgufReader.open(java.nio.file.Path.of(modelPath))) {
				architecture = r.metaString("general.architecture");
				headDim = cab.ml.juno.node.LlamaConfig.from(r).headDim();
				expanded = cab.ml.juno.node.ExpandedWeightsNotice.consoleNotice(r, lora, !useGpu,
						cab.ml.juno.node.GpuAttentionSupport.cudaBackendExpected());
			} catch (Exception e) {
				// the model load reports an unreadable file itself; a width it cannot read stays unknown
			}
		}
		String notice = cab.ml.juno.node.GpuResidencyOptions.consoleNotice(architecture, lora, !useGpu);
		if (notice != null)
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, notice, Color.RESET));
		String attention = cab.ml.juno.node.GpuAttentionSupport.consoleNotice(architecture, lora, !useGpu,
				cab.ml.juno.node.GpuAttentionSupport.cudaBackendExpected());
		if (attention != null)
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, attention, Color.RESET));
		String deviceKv = cab.ml.juno.node.DeviceKvTypeNotice.consoleNotice(architecture, headDim, lora, !useGpu,
				cab.ml.juno.node.GpuAttentionSupport.cudaBackendExpected(),
				cab.ml.juno.kvcache.CacheTypeOptions.fromEnv());
		if (deviceKv != null)
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, deviceKv, Color.RESET));
		if (expanded != null)
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, expanded, Color.RESET));
	}

	private static void configureLogging() {
		boolean effectiveVerbose = verbose || Boolean.getBoolean("JUNO_VERBOSE")
				|| "true".equalsIgnoreCase(System.getenv("JUNO_VERBOSE"));
		if (!effectiveVerbose) {
			java.util.logging.LogManager.getLogManager().reset();
			java.util.logging.Logger.getLogger("").setLevel(java.util.logging.Level.OFF);
			for (String ns : new String[] { "io.grpc", "io.netty", "cab.ml.juno", "com.google", "org.slf4j", "" }) {
				java.util.logging.Logger.getLogger(ns).setLevel(java.util.logging.Level.OFF);
			}
		}
	}

	// ── Standard arguments ────────────────────────────────────────────────────
	private static String modelPath = null;
	/**
	 * {@code --hf repo[:quant]} — resolves into the effective model path via
	 * {@link HfGgufFetcher}. Mutually agreeing with {@code --model-path}: if both
	 * are given and resolve to different files, startup fails with a clear error
	 * rather than silently picking one (see {@link #main}).
	 */
	private static String hfSpec = null;
	/**
	 * Path to a separate mmproj GGUF holding the CLIP vision encoder (see
	 * {@link cab.ml.juno.vision.VisionModelPaths}). Real-world multimodal GGUF
	 * releases (LLaVA, Qwen-VL, SmolVLM, ...) never merge the vision encoder
	 * into the base LLM file; without this path {@code --api-port} vision
	 * routes are never registered for those models, even though
	 * {@code --model-path} points at a genuine I2T model.
	 */
	private static String mmprojPath = null;
	private static ActivationDtype dtype = ActivationDtype.FLOAT16;
	private static int maxTokens = 200;
	private static float temperature = 0.7f;
	private static int topK = 50;
	private static float topP = 0.9f;
	private static boolean localMode = false;
	private static int nodeCount = 3;
	private static boolean verbose = false;
	private static boolean help = false;
	private static ParallelismType pType = ParallelismType.PIPELINE;
	private static String jfrDuration = null;
	// ── Health server flag ────────────────────────────────────────────────────
	/** When true, start a health sidecar alongside the normal run mode. */
	private static boolean healthMode = false;
	private static int healthPort = cab.ml.juno.health.HealthMain.DEFAULT_PORT;
	/**
	 * Active reporters — wired from runLocalRepl(); used to record per-inference
	 * latency.
	 */
	private static final java.util.List<HealthReporter> activeReporters = new java.util.ArrayList<>();
	/** Optional local REST API port (OpenAI-compatible endpoint included). */
	private static int apiPort = -1;
	/** --embeddings: enables POST /v1/embeddings on the local/cluster API server. */
	private static boolean embeddingsEnabled = false;
	/** --pooling mean|cls|last (default mean) for POST /v1/embeddings. */
	private static String pooling = null;
	/** Prefill strategy: batched (default) or single (legacy sequential loop). */
	private static cab.ml.juno.coordinator.PrefillMode prefillMode = cab.ml.juno.coordinator.PrefillMode.BATCHED;
	private static Integer prefillBatch = null; // null → env or default 32
	/** --spec-type none|ngram-simple|draft-simple (default none): speculative decoding. */
	private static String specType = null; // null → env or default none
	private static Integer specNgramN = null; // null → env or default 3
	private static Integer specNgramM = null; // null → env or default 4 (also draft-simple's tokens-per-round)
	/** --model-draft PATH: draft model GGUF for --spec-type draft-simple; local mode only. */
	private static String modelDraftPath = null; // null → env or unset
	// ── Byte-order argument ───────────────────────────────────────────────────
	/** Activation codec byte order: {@code "BE"} (default) or {@code "LE"}. */
	private static String byteOrder = "BE";
	// ── GPU arguments ─────────────────────────────────────────────────────────
	private static boolean useGpu = true; // use CPU
	private static String gpuLayers = null; // null → env or default auto
	private static String threads = null; // null → env JUNO_THREADS or all processors
	private static String mmq = null; // null → env or default auto
	private static String gpuAttention = null; // null → env or default auto
	private static String contextShift = null; // --context-shift on|off; null → env or default off
	private static String gpuResidency = null; // null → env or default off
	private static String cacheTypeK = null; // null → env or default f16
	private static String cacheTypeV = null; // null → env or default f16
	private static String schedule = null; // null → env or default static
	private static String kvPageSize = null; // null → env or default 16
	private static String prefixCacheTokens = null; // null → env or default (one context)
	private static String mmapWeights = null; // null → auto (system property juno.mmapWeights)
	private static String ggufRopeFix = null; // null → true (system property juno.ggufRopeFix)
	private static String encoderGelu = null; // null → tanh (system property juno.encoderGelu)
	private static String sessionDir = null; // null → env or none (session save/restore refused)
	private static Integer parallel = null; // null → env or default 1
	private static Long batchWindowMs = null; // null → env or default when parallel > 1
	private static Integer maxBiasEntries = null; // null → -D / env or default 300
	private static Integer maxChoices = null; // null → -D / env or default 16
	private static String choicesStream = null; // null → -D / env or default interleaved
	private static cab.ml.juno.coordinator.SamplingFieldOptions samplingFieldOptions;
	private static String grammarFile = null;
	private static String jsonSchemaFile = null;
	private static GbnfGrammar cliGrammar = null;
	// ── LoRA arguments ────────────────────────────────────────────────────────
	private static boolean loraMode = false;
	private static String loraPath = null; // auto-derived if null
	private static String loraPlayPath = null; // --lora-play: apply .lora file(s) at inference; see LoraPlaySpec
	private static String loraServe = null; // --lora-serve: name=path adapters picked per request (x_juno_loras)
	// --profile-model: an embedding model that reports on each training set and profiles the adapter
	private static String profileModel = null;
	private static String profileDuplicates = LoraProfileOptions.DEFAULT_DUPLICATES;
	private static String profileClusters = LoraProfileOptions.DEFAULT_CLUSTERS;
	private static LoraProfiler loraProfiler = null;
	private static int loraRank = 8;
	private static float loraAlpha = -1f; // sentinel: default to loraRank
	private static double loraLr = 1e-4;
	private static int loraMaxIters = 50;
	private static int loraMaxItersQa = 50;
	private static float loraLossTargetText = 1.8f;
	private static float loraLossTargetQa = 0.5f;
	private static float loraEarlyStop = 0.25f; // stop training when loss drops below this
	private static String loraTargets = "qv";
	private static int loraGradientAccumulation = 1;
	private static float loraMaxGradNorm = 1.0f;
	private static String loraLrSchedule = "constant";
	private static int loraWarmupSteps = 0;
	private static double loraMinLr = 0.0;
	private static double loraWeightDecay = 0.01;
	private static double loraPlusRatio = 1.0;
	private static float loraDropout = 0f;
	private static long loraSeed = 42L;
	private static float loraValidationSplit = 0f;
	private static int loraValidationPatience = 0;
	private static float loraValidationMinDelta = 0f;
	private static String loraAdapterMode = "lora";
	private static String loraScaling = "standard";
	private static String loraInit = "kaiming-uniform";
	private static int loraChunkTokens = LoraCorpusLimit.DEFAULT_CHUNK_TOKENS;
	private static int loraMaxTrainTokens = 0;
	private static String loraTrainDevice = cab.ml.juno.node.LoraTrainDevice.AUTO;
	private static int loraMicrobatch = cab.ml.juno.node.LoraMicrobatch.DEFAULT;
	/** Resolved after handler open: cpu|cuda|rocm (for JFR identity). */
	private static String loraResolvedTrainDevice = "cpu";
	private static LlamaConfig loraModelConfig; // set in runLoraRepl for /reset

	/** Active programmatic JFR session (local / lora); stopped and extracted on exit. */
	private static volatile Recording activeJfrRecording;
	private static volatile Path activeJfrFile;
	private static volatile String activeJfrModelStem;
	private static volatile String activeJfrModelFilename;
	private static final Object jfrLock = new Object();
	private static volatile boolean jfrExtracted;
	private static LoraTrainingConfig currentTrainingConfig() {
		LoraCliOptions o = new LoraCliOptions();
		o.rank = loraRank;
		o.alpha = loraAlpha;
		o.lr = loraLr;
		o.targets = loraTargets;
		o.gradientAccumulation = loraGradientAccumulation;
		o.maxGradNorm = loraMaxGradNorm;
		o.lrSchedule = loraLrSchedule;
		o.warmupSteps = loraWarmupSteps;
		o.minLr = loraMinLr;
		o.weightDecay = loraWeightDecay;
		o.loraPlusRatio = loraPlusRatio;
		o.dropout = loraDropout;
		o.seed = loraSeed;
		o.validationSplit = loraValidationSplit;
		o.validationPatience = loraValidationPatience;
		o.validationMinDelta = loraValidationMinDelta;
		o.mode = loraAdapterMode;
		o.scaling = loraScaling;
		o.init = loraInit;
		o.chunkTokens = loraChunkTokens;
		o.maxTrainTokens = loraMaxTrainTokens;
		o.architecture = loraModelConfig != null ? loraModelConfig.architecture() : "";
		o.trainDevice = loraResolvedTrainDevice != null && !loraResolvedTrainDevice.isBlank()
				? loraResolvedTrainDevice
				: loraTrainDevice;
		o.microbatch = loraMicrobatch;
		return o.toTrainingConfig();
	}

	private static SamplingParams samplingParamsFromCli() {
		SamplingParams params = SamplingParams.defaults().withMaxTokens(maxTokens).withTemperature(temperature)
				.withTopK(topK).withTopP(topP);
		if (cliGrammar != null)
			params = params.withGrammar(cliGrammar);
		return temperature < 1e-6f ? params.withGreedy(true) : params;
	}

	/** The resolved {@code --max-bias-entries}, {@code --max-choices} and {@code --choices-stream}. */
	static cab.ml.juno.coordinator.SamplingFieldOptions samplingFieldOptions() {
		if (samplingFieldOptions == null)
			samplingFieldOptions = cab.ml.juno.coordinator.SamplingFieldOptions.resolve(maxBiasEntries, maxChoices,
					choicesStream);
		return samplingFieldOptions;
	}

	private static int parseIntFlag(String[] args, int i, String flag) {
		if (i >= args.length)
			throw new IllegalArgumentException(flag + " requires an integer");
		try {
			return Integer.parseInt(args[i].strip());
		} catch (NumberFormatException e) {
			throw new IllegalArgumentException(flag + " must be an integer, got: " + args[i]);
		}
	}

	public static void main(String[] args) throws Exception {
		AnsiSupport.enable();
		applyLoraEnvDefaults();
		applyGpuEnvDefaults();
		parseArgs(args);
		if (help) {
			printHelp();
			System.exit(0);
		}
		configureLogging();

		// ── Health sidecar — start in background then continue normally ──────
		if (healthMode) {
			cab.ml.juno.health.HealthMain.startBackground(
				healthPort, cab.ml.juno.health.HealthThresholds.defaults());
		}

		if (hfSpec != null)
			resolveHfSpecOrExit();

		if (modelPath == null) {
			System.err.println("ERROR: --model-path (or --hf) is required");
			printHelp();
			System.exit(1);
		}
		if (!Path.of(modelPath).toFile().exists()) {
			System.err.println("ERROR: Model file not found: " + modelPath);
			System.exit(1);
		}
		if (mmprojPath != null && !Path.of(mmprojPath).toFile().exists()) {
			System.err.println("ERROR: mmproj file not found: " + mmprojPath);
			System.exit(1);
		}
		if (modelDraftPath != null && !Path.of(modelDraftPath).toFile().exists()) {
			System.err.println("ERROR: --model-draft file not found: " + modelDraftPath);
			System.exit(1);
		}
		loadCliGrammarOrExit();
		try {
			samplingFieldOptions = cab.ml.juno.coordinator.SamplingFieldOptions.resolve(maxBiasEntries, maxChoices,
					choicesStream);
		} catch (IllegalArgumentException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
		}

		// LoRA forces single in-process node
		if (loraMode) {
			localMode = true;
			nodeCount = 1;
			if (loraAlpha < 0)
				loraAlpha = loraRank;
			if (loraPath == null)
				loraPath = deriveLoraPath(modelPath);
		}
		openProfilerOrExit();

		cab.ml.juno.kvcache.ServeScheduleOptions requestedSchedule = schedule != null
				? cab.ml.juno.kvcache.ServeScheduleOptions.parse(schedule)
				: cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv();
		boolean clusterLaunch = !localMode && !loraMode;

		// --spec-type draft-simple loads a second full pipeline for its own draft
		// model — wired for the local single-shard REPL only (runLocalRepl()). Fail
		// closed here, before any model loading, rather than let LoRA train/play or
		// cluster/tensor-parallel mode silently ignore --model-draft or crash later
		// with a misleading "requires --model-draft" error when the flag was in fact
		// set.
		try {
			cab.ml.juno.coordinator.SpeculativeDecodeOptions specCheck = cab.ml.juno.coordinator.SpeculativeDecodeOptions
					.resolve(specType, specNgramN, specNgramM, modelDraftPath);
			if (specCheck.specType() == cab.ml.juno.coordinator.SpeculativeDecodeOptions.SpecType.DRAFT_SIMPLE
					&& (loraMode || clusterLaunch)) {
				System.err.println("ERROR: --spec-type draft-simple is local-mode only — not yet supported for "
						+ "--lora-play, LoRA train, or cluster/tensor-parallel mode (documentation chapter 13.8)");
				System.exit(1);
			}
		} catch (IllegalArgumentException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
		}

		// Context shift rewrites a request's KV in place on every stage that holds it;
		// the cluster pipelines have no call for that, so refuse it here rather than
		// let the first long request fail mid-stream.
		try {
			String shiftSpec = contextShift != null ? contextShift
					: System.getenv(cab.ml.juno.coordinator.ContextShiftOptions.PROPERTY);
			if (cab.ml.juno.coordinator.ContextShiftOptions.parse(shiftSpec) && clusterLaunch) {
				System.err.println("ERROR: --context-shift is local-mode only: the cluster pipelines cannot shift a"
						+ " request's KV cache (documentation chapter 13.3)");
				System.exit(1);
			}
		} catch (IllegalArgumentException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
		}

		var scheduleResolution = cab.ml.juno.coordinator.ServeSchedulePolicy.resolve(requestedSchedule,
				clusterLaunch ? cab.ml.juno.coordinator.ServeSchedulePolicy.Topology.CLUSTER
						: cab.ml.juno.coordinator.ServeSchedulePolicy.Topology.LOCAL);
		scheduleResolution.applyToEnv();
		schedule = scheduleResolution.options().mode().name().toLowerCase();
		if (scheduleResolution.fallback())
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, scheduleResolution.warning(),
					Color.RESET));

		applyCpuThreads();
		System.setProperty("JUNO_USE_GPU", String.valueOf(useGpu));
		if (gpuLayers != null)
			System.setProperty(GpuLayerOffload.ENV_PROPERTY, gpuLayers);
		if (mmq != null)
			System.setProperty(MmqOptions.ENV_PROPERTY, mmq);
		if (gpuAttention != null)
			System.setProperty(cab.ml.juno.node.GpuAttentionOptions.ENV_PROPERTY, gpuAttention);
		if (contextShift != null)
			System.setProperty(cab.ml.juno.coordinator.ContextShiftOptions.PROPERTY, contextShift);
		if (gpuResidency != null)
			System.setProperty(cab.ml.juno.node.GpuResidencyOptions.ENV_PROPERTY, gpuResidency);
		if (cacheTypeK != null)
			System.setProperty(cab.ml.juno.kvcache.CacheTypeOptions.ENV_K, cacheTypeK);
		if (cacheTypeV != null)
			System.setProperty(cab.ml.juno.kvcache.CacheTypeOptions.ENV_V, cacheTypeV);
		if (schedule != null)
			System.setProperty(cab.ml.juno.kvcache.ServeScheduleOptions.ENV, schedule);
		if (kvPageSize != null)
			System.setProperty(cab.ml.juno.kvcache.KvPageSizeOptions.ENV, kvPageSize);
		if (prefixCacheTokens != null)
			System.setProperty(cab.ml.juno.kvcache.SharedPrefixOptions.ENV, prefixCacheTokens);
		if (sessionDir != null)
			System.setProperty(cab.ml.juno.kvcache.SessionDirOptions.ENV, sessionDir);
		if (mmapWeights != null)
			System.setProperty(cab.ml.juno.node.WeightMapping.PROPERTY, mmapWeights);
		if (ggufRopeFix != null)
			System.setProperty(cab.ml.juno.node.GgufRopeFix.PROPERTY, ggufRopeFix);
		if (encoderGelu != null)
			System.setProperty(cab.ml.juno.node.EncoderGelu.PROPERTY, encoderGelu);
		if (loraPlayPath != null)
			System.setProperty(cab.ml.juno.node.LoraMmqPolicy.PLAY_PATH_PROPERTY, loraPlayPath);
		if (loraServe != null)
			System.setProperty(cab.ml.juno.node.LoraMmqPolicy.SERVE_PROPERTY, loraServe);
		System.setProperty("juno.byteOrder", byteOrder);
		System.setProperty("MODEL_PATH", modelPath);
		System.setProperty("DTYPE", dtype.name());
		System.setProperty("MAX_TOKENS", String.valueOf(maxTokens));
		System.setProperty("TEMPERATURE", String.valueOf(temperature));
		System.setProperty("TOP_K", String.valueOf(topK));
		System.setProperty("TOP_P", String.valueOf(topP));
		if (verbose)
			System.setProperty("JUNO_VERBOSE", "true");
		// For local, cluster, and lora modes, ConsoleMain manages JFR programmatically via
		// startLocalJfr() / startClusterJfr() / startLoraJfr() — no JVM flag is involved.
		if (jfrDuration != null && !localMode && !loraMode)
			System.setProperty("juno.jfr.duration", jfrDuration);

		banner();
		printGpuPathNotices();

		// SIMD diagnostic + policy: vector width, and which quant phases use
		// Vector vs scalar (weight-stationary accumulate stays scalar).
		System.out.println(
				String.format("  %s%s%s%n", Color.GREEN, cab.ml.juno.node.VectorQuantKernels.diagnosticSummary(),
						Color.RESET));
		System.out.println(
				String.format("  %s%s%s%n", Color.GREEN, cab.ml.juno.node.VectorQuantKernels.policySummary(),
						Color.RESET));

		// CPU matmul thread count (--threads / JUNO_THREADS) and kernel choice.
		System.out.println(
				String.format("  %s%s%s%n", Color.GREEN, cab.ml.juno.node.SimdThreadPool.diagnosticSummary(),
						Color.RESET));
		System.out.println(String.format("  %s%s%s%n", Color.GREEN,
				cab.ml.juno.node.WeightMapping.startupSummary(), Color.RESET));

		printKvSchedulePolicy();

		// A refused model file is reported in one line, not as a stack trace. The
		// architecture is checked before anything else reads the file, so it is the
		// reason given when a file fails more than one check.
		try {
			cab.ml.juno.node.ModelFileGate.requireLoadable(Path.of(modelPath));
			if (cab.ml.juno.node.ModelFileGate.isEncoder(Path.of(modelPath)) || cab.ml.juno.node.Rerankers.isReranker(Path.of(modelPath))) {
				runEncoder();
				return;
			}
			if (loraMode && jfrDuration != null) {
				startLoraJfr();
			} else if (loraMode) {
				runLoraRepl();
			} else if (localMode && jfrDuration != null) {
				startLocalJfr();
			} else if (localMode) {
				runLocalRepl();
			} else if (jfrDuration != null) {
				startClusterJfr();
			} else {
				runClusterRepl();
			}
		} catch (cab.ml.juno.node.UnsupportedModelException
				| cab.ml.juno.tokenizer.UnsupportedPreTokenizerException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
		}
	}

	/**
	 * An embedding model or a reranker (encoder file): local mode serves it ({@code POST /v1/embeddings} or
	 * {@code POST /v1/rerank} with {@code --api-port}, and the embed or rerank console); every surface that generates text, and every flag that cannot
	 * apply, refuses it in one "ERROR:" line with exit status 1 or prints one notice ({@link EncoderSurfaces}).
	 */
	/** A non-default {@code --encoderGelu} is stated when the model is a BERT encoder, the one it applies to. */
	private static void printEncoderGelu(String architecture) {
		if ("bert".equals(architecture)
				&& cab.ml.juno.node.EncoderGelu.configured() == cab.ml.juno.node.EncoderGelu.Mode.EXACT)
			print(Color.GREEN + "  - GELU: exact (--encoderGelu exact; the default is the tanh approximation)" + Color.RESET);
	}

	private static void runEncoder() throws Exception {
		Path file = Path.of(modelPath);
		EncoderSurfaces.Mode mode = loraMode ? EncoderSurfaces.Mode.LORA_TRAIN
				: localMode ? EncoderSurfaces.Mode.LOCAL : EncoderSurfaces.Mode.CLUSTER;
		boolean reranker = cab.ml.juno.node.Rerankers.isReranker(file);
		EncoderSurfaces.Decision decision = EncoderSurfaces.decide(mode,
				new EncoderSurfaces.Flags(loraPlayback(), mmprojPath != null, schedule, prefillBatch, useGpu,
						gpuLayers, parallel, pooling),
				file.getFileName().toString(), reranker);
		if (decision.refusal() != null) {
			System.err.println("ERROR: " + decision.refusal());
			System.exit(1);
		}
		for (String notice : decision.notices())
			print(Color.YELLOW + "  - " + notice + Color.RESET);
		if (jfrDuration != null)
			print(Color.YELLOW + "  - --jfr: the recording covers text generation; it is not started for "
					+ (reranker ? "a reranker." : "an embedding model.") + Color.RESET);
		if (reranker) {
			RerankModel rerank = RerankModel.load(file);
			print(Color.GREEN + "  - " + RerankConsole.startupLine(rerank, apiPort) + Color.RESET);
			printEncoderGelu(rerank.architecture());
			if (apiPort > 0) {
				cab.ml.juno.coordinator.RerankApiServer server = rerank.apiServer();
				cab.ml.juno.player.models.ModelStoreRoutes.attach(server);
				server.start(apiPort);
				Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(server::stop));
			}
			RerankConsole.loop(rerank, System.out);
			return;
		}
		EncoderModel model = EncoderModel.load(file);
		print(Color.GREEN + "  - " + EncoderConsole.startupLine(model, apiPort) + Color.RESET);
		printEncoderGelu(model.encoder().config().architecture());
		if (apiPort > 0) {
			cab.ml.juno.coordinator.EncoderApiServer server = model.apiServer();
			cab.ml.juno.player.models.ModelStoreRoutes.attach(server);
			server.start(apiPort);
			Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(server::stop));
		}
		EncoderConsole.loop(model, System.out);
	}

	/**
	 * Resolves {@code --hf repo[:quant]} into {@link #modelPath} via
	 * {@link HfGgufFetcher} (downloading into the fetcher's cache directory if
	 * not already cached). Chosen design: {@code --hf} populates the
	 * effective model path; when {@code --model-path} is also given and resolves
	 * to a different file, startup fails with a clear error instead of silently
	 * preferring one flag over the other.
	 */
	private static void resolveHfSpecOrExit() {
		Path resolved;
		try {
			System.out.println(String.format("  %sResolving --hf %s …%s", Color.DIM, hfSpec, Color.RESET));
			resolved = new HfGgufFetcher().resolve(hfSpec);
		} catch (Exception e) {
			System.err.println("ERROR: --hf " + hfSpec + " could not be resolved: " + e.getMessage());
			System.exit(1);
			return; // unreachable — keeps the compiler happy about 'resolved' below
		}
		if (modelPath != null) {
			Path explicit = Path.of(modelPath).toAbsolutePath().normalize();
			Path fromHf = resolved.toAbsolutePath().normalize();
			if (!explicit.equals(fromHf)) {
				System.err.println("ERROR: --hf " + hfSpec + " resolved to " + fromHf
						+ " but --model-path explicitly set " + explicit + " — these disagree.");
				System.err.println("       Pass only one of --hf / --model-path, or point --model-path at the "
						+ "same file --hf would resolve to.");
				System.exit(1);
			}
			// Equal — the user redundantly named the same file both ways; keep --model-path as-is.
			return;
		}
		modelPath = resolved.toString();
		System.out.println(
				String.format("  %s--hf %s resolved to %s%s", Color.GREEN, hfSpec, modelPath, Color.RESET));
	}

	/**
	 * Applies {@code --threads} (or {@code JUNO_THREADS}) to every CPU matmul in this
	 * JVM, and records it as {@code -Djuno.threads} so forked cluster nodes receive it.
	 * Fails closed on a value that is not a positive integer, and on the removed
	 * {@code -Djuno.simd.pool.size}, which no longer sizes anything.
	 */
	private static void applyCpuThreads() {
		if (System.getProperty(cab.ml.juno.node.SimdThreadPool.REMOVED_POOL_SIZE_PROPERTY) != null) {
			System.err.println("ERROR: -D" + cab.ml.juno.node.SimdThreadPool.REMOVED_POOL_SIZE_PROPERTY
					+ " is no longer read; set the CPU matmul thread count with --threads N (or JUNO_THREADS).");
			System.exit(1);
		}
		if (threads == null)
			return;
		int n;
		try {
			n = parseThreads(threads);
		} catch (IllegalArgumentException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
			return;
		}
		System.setProperty(cab.ml.juno.node.CpuThreads.PROPERTY, String.valueOf(n));
		cab.ml.juno.node.CpuThreads.setThreads(n);
	}

	/**
	 * The {@code --threads} value as a positive count.
	 *
	 * @throws IllegalArgumentException naming the value if it is not a positive integer
	 */
	static int parseThreads(String value) {
		try {
			int n = Integer.parseInt(value.strip());
			if (n >= 1)
				return n;
		} catch (NumberFormatException ignored) {
			// reported below
		}
		throw new IllegalArgumentException("--threads must be a positive integer, got '" + value + "'");
	}

	private static void applyGpuEnvDefaults() {
		if (threads == null) {
			String env = System.getenv(cab.ml.juno.node.CpuThreads.ENV);
			if (env != null && !env.isBlank())
				threads = env.strip();
		}
		if (gpuLayers == null) {
			String env = System.getenv(GpuLayerOffload.ENV_PROPERTY);
			if (env != null && !env.isBlank())
				gpuLayers = env.strip();
		}
		if (mmq == null) {
			String env = System.getenv(MmqOptions.ENV_PROPERTY);
			if (env != null && !env.isBlank())
				mmq = env.strip();
		}
		if (gpuAttention == null) {
			String env = System.getenv(cab.ml.juno.node.GpuAttentionOptions.ENV_PROPERTY);
			if (env != null && !env.isBlank())
				gpuAttention = env.strip();
		}
		if (gpuResidency == null) {
			String env = System.getenv(cab.ml.juno.node.GpuResidencyOptions.ENV_PROPERTY);
			if (env != null && !env.isBlank())
				gpuResidency = env.strip();
		}
		if (cacheTypeK == null) {
			String env = System.getenv(cab.ml.juno.kvcache.CacheTypeOptions.ENV_K);
			if (env != null && !env.isBlank())
				cacheTypeK = env.strip();
		}
		if (cacheTypeV == null) {
			String env = System.getenv(cab.ml.juno.kvcache.CacheTypeOptions.ENV_V);
			if (env != null && !env.isBlank())
				cacheTypeV = env.strip();
		}
		if (schedule == null) {
			String env = System.getenv(cab.ml.juno.kvcache.ServeScheduleOptions.ENV);
			if (env != null && !env.isBlank())
				schedule = env.strip();
		}
		if (kvPageSize == null) {
			String env = System.getenv(cab.ml.juno.kvcache.KvPageSizeOptions.ENV);
			if (env != null && !env.isBlank())
				kvPageSize = env.strip();
		}
		if (sessionDir == null) {
			String env = System.getenv(cab.ml.juno.kvcache.SessionDirOptions.ENV);
			if (env != null && !env.isBlank())
				sessionDir = env.strip();
		}
		if (loraServe != null) {
			try {
				cab.ml.juno.lora.LoraServeSpec.parse(loraServe);
			} catch (IllegalArgumentException e) {
				System.err.println("ERROR: " + e.getMessage());
				System.exit(1);
			}
			if (loraMode) {
				System.err.println("ERROR: --lora-serve plays adapters per request; ./juno lora trains one. "
						+ "Serve the trained adapter with ./juno local --lora-serve name=<adapter>.lora");
				System.exit(1);
			}
			if (sessionDir != null) {
				System.err.println("ERROR: --session-dir cannot be combined with --lora-serve: a saved session's KV "
						+ "does not record which adapters (x_juno_loras) wrote it");
				System.exit(1);
			}
		}
		if (prefixCacheTokens == null) {
			String env = System.getenv(cab.ml.juno.kvcache.SharedPrefixOptions.ENV);
			if (env != null && !env.isBlank()) {
				cab.ml.juno.kvcache.SharedPrefixOptions.parse(env);
				prefixCacheTokens = env.strip();
			}
		}
		if (parallel == null) {
			String env = System.getenv(ServeBatchOptions.ENV_PARALLEL);
			if (env != null && !env.isBlank())
				parallel = Integer.parseInt(env.strip());
		}
		if (batchWindowMs == null) {
			String env = System.getenv(ServeBatchOptions.ENV_BATCH_WINDOW_MS);
			if (env != null && !env.isBlank())
				batchWindowMs = Long.parseLong(env.strip());
		}
		if (prefillBatch == null) {
			String env = System.getenv(PrefillBatchOptions.ENV_PREFILL_BATCH);
			if (env != null && !env.isBlank())
				prefillBatch = Integer.parseInt(env.strip());
		}
		if (grammarFile == null) {
			String env = System.getenv("JUNO_GRAMMAR_FILE");
			if (env != null && !env.isBlank())
				grammarFile = env.strip();
		}
		if (jsonSchemaFile == null) {
			String env = System.getenv("JUNO_JSON_SCHEMA_FILE");
			if (env != null && !env.isBlank())
				jsonSchemaFile = env.strip();
		}
	}

	/** REPL-visible shared prompt prefix policy (JUL alone is off without --verbose). */
	private static void printSharedPrefixPolicy(GenerationLoop loop) {
		System.out.println(String.format("  %s%s%s%n", Color.GREEN, loop.sharedPrefixSummary(), Color.RESET));
	}

	/** REPL-visible KV path policy (JUL alone is off without --verbose). */
	private static void printKvSchedulePolicy() {
		var sched = cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv();
		var page = cab.ml.juno.kvcache.KvPageSizeOptions.fromEnv();
		var types = cab.ml.juno.kvcache.CacheTypeOptions.fromEnv();
		StringBuilder sb = new StringBuilder(sched.policySummary());
		sb.append(' ').append(types.policySummary());
		if (sched.usesPagedKv()) {
			sb.append(' ').append(page.policySummary());
			sb.append(" (paged KV; continuous batching on local/single-shard)");
		} else {
			sb.append(" kv-page-size ignored (dense)");
		}
		System.out.println(String.format("  %s%s%s%n", Color.GREEN, sb, Color.RESET));
		String keyPrecision = cab.ml.juno.kvcache.KvKeyPrecisionNotice.notice(types);
		if (keyPrecision != null)
			System.out.println(String.format("  %sWARNING: %s%s%n", Color.YELLOW, keyPrecision, Color.RESET));
		if (loraMode && sched.mode() == cab.ml.juno.kvcache.ServeScheduleOptions.Mode.CONTINUOUS) {
			System.out.println(String.format(
					"  %sWARNING: schedule=continuous is a no-op for LoRA training (ephemeral float KV; no running-set engine)%s%n",
					Color.YELLOW, Color.RESET));
		}
	}

	private static void applyLoraEnvDefaults() {
		LoraCliOptions env = LoraCliOptions.fromEnvDefaults();
		loraTargets = env.targets;
		loraGradientAccumulation = env.gradientAccumulation;
		loraMaxGradNorm = env.maxGradNorm;
		loraLrSchedule = env.lrSchedule;
		loraWarmupSteps = env.warmupSteps;
		loraMinLr = env.minLr;
		loraWeightDecay = env.weightDecay;
		loraPlusRatio = env.loraPlusRatio;
		loraDropout = env.dropout;
		loraSeed = env.seed;
		loraValidationSplit = env.validationSplit;
		loraValidationPatience = env.validationPatience;
		loraValidationMinDelta = env.validationMinDelta;
		loraAdapterMode = env.mode;
		loraScaling = env.scaling;
		loraInit = env.init;
		loraChunkTokens = env.chunkTokens;
		loraMaxTrainTokens = env.maxTrainTokens;
		loraTrainDevice = env.trainDevice;
		loraMicrobatch = env.microbatch;
	}

	private static void loadCliGrammarOrExit() {
		if (grammarFile != null && jsonSchemaFile != null) {
			System.err.println("ERROR: --grammar-file and --json-schema-file are mutually exclusive");
			System.exit(1);
		}
		try {
			if (grammarFile != null) {
				Path p = Path.of(grammarFile);
				if (!p.toFile().isFile()) {
					System.err.println("ERROR: grammar file not found: " + grammarFile);
					System.exit(1);
				}
				cliGrammar = GbnfGrammar.parse(Files.readString(p));
			} else if (jsonSchemaFile != null) {
				Path p = Path.of(jsonSchemaFile);
				if (!p.toFile().isFile()) {
					System.err.println("ERROR: JSON Schema file not found: " + jsonSchemaFile);
					System.exit(1);
				}
				cliGrammar = JsonSchemaToGbnf.compileGrammar(Files.readString(p));
			}
		} catch (Exception e) {
			System.err.println("ERROR: failed to load constrained-decoding grammar: " + e.getMessage());
			System.exit(1);
		}
		if (loraMode && cliGrammar != null) {
			System.out.println(
					"  WARNING: --grammar-file / --json-schema-file apply to inference REPL only; LoRA /train ignores them");
		}
	}

	private static void parseArgs(String[] args) {
		for (int i = 0; i < args.length; i++) {
			if (args[i].startsWith("--encoderGelu=")) {
				encoderGelu = cab.ml.juno.node.EncoderGelu.parse(args[i].substring(14)).flagValue();
				continue;
			}
			if (args[i].startsWith("--ggufRopeFix=")) {
				ggufRopeFix = String.valueOf(cab.ml.juno.node.GgufRopeFix.parse(args[i].substring(14)));
				continue;
			}
			switch (args[i]) {
			case "--model-path":
				if (i + 1 < args.length)
					modelPath = args[++i];
				break;
			case "--hf":
				if (i + 1 < args.length)
					hfSpec = args[++i];
				break;
			case "--mmproj-path":
				if (i + 1 < args.length)
					mmprojPath = args[++i];
				break;
			case "--prefill":
				if (i + 1 < args.length)
					prefillMode = parsePrefillMode(args[++i]);
				break;
			case "--prefill-batch":
				if (i + 1 < args.length)
					prefillBatch = parseInt(args[++i], PrefillBatchOptions.DEFAULT_CHUNK_SIZE);
				break;
			case "--spec-type":
				if (i + 1 < args.length)
					specType = args[++i];
				break;
			case "--spec-ngram-n":
				if (i + 1 < args.length)
					specNgramN = parseInt(args[++i],
							cab.ml.juno.coordinator.SpeculativeDecodeOptions.DEFAULT_NGRAM_N);
				break;
			case "--spec-ngram-m":
				if (i + 1 < args.length)
					specNgramM = parseInt(args[++i],
							cab.ml.juno.coordinator.SpeculativeDecodeOptions.DEFAULT_NGRAM_M);
				break;
			case "--model-draft":
				if (i + 1 < args.length)
					modelDraftPath = args[++i];
				break;
			case "--dtype":
				if (i + 1 < args.length)
					dtype = parseDtype(args[++i]);
				break;
			case "--max-tokens":
				if (i + 1 < args.length)
					maxTokens = parseInt(args[++i], 200);
				break;
			case "--top-k":
				if (i + 1 < args.length)
					topK = parseInt(args[++i], 50);
				break;
			case "--top-p":
				if (i + 1 < args.length)
					topP = parseFloat(args[++i], 0.9f);
				break;
			case "--temperature":
				if (i + 1 < args.length)
					temperature = parseFloat(args[++i], 0.7f);
				break;
			case "--pType":
			case "--ptype":
				if (i + 1 < args.length)
					pType = parseParallelismType(args[++i]);
				break;
			case "--heap":
				if (i + 1 < args.length)
					i++;
				break;
			case "--jfr":
				if (i + 1 < args.length)
					jfrDuration = args[++i];
				break;
			case "--local":
				localMode = true;
				break;
			case "--nodes":
				if (i + 1 < args.length)
					nodeCount = parseInt(args[++i], 3);
				break;
			// ── Byte order ───────────────────────────────────────────────────────
			case "--byteOrder":
			case "--byte-order":
			case "--byteorder":
				if (i + 1 < args.length) {
					String bo = args[++i].toUpperCase();
					byteOrder = "LE".equals(bo) ? "LE" : "BE";
				}
				break;
			// ── GPU ──────────────────────────────────────────────────────────
			case "--gpu":
				useGpu = true;
				break;
			case "--cpu":
				useGpu = false;
				break;
			case "--threads":
				if (i + 1 < args.length)
					threads = args[++i];
				break;
			case "--gpu-layers":
				if (i + 1 < args.length)
					gpuLayers = args[++i];
				break;
			case "--mmq":
				if (i + 1 < args.length)
					mmq = args[++i];
				break;
			case "--gpu-attention":
				if (i + 1 < args.length)
					gpuAttention = args[++i];
				break;
			case "--context-shift":
				if (i + 1 < args.length)
					contextShift = args[++i];
				break;
			case "--gpu-residency":
				if (i + 1 < args.length) {
					gpuResidency = args[++i];
					// Fail at the command line on a typo, not at the first model load.
					cab.ml.juno.node.GpuResidencyOptions.parse(gpuResidency);
				}
				break;
			case "--cache-type-k":
				if (i + 1 < args.length)
					cacheTypeK = args[++i];
				break;
			case "--cache-type-v":
				if (i + 1 < args.length)
					cacheTypeV = args[++i];
				break;
			case "--schedule":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--schedule requires static|continuous");
				schedule = args[++i];
				cab.ml.juno.kvcache.ServeScheduleOptions.parse(schedule);
				break;
			case "--encoderGelu":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--encoderGelu requires tanh|exact");
				encoderGelu = cab.ml.juno.node.EncoderGelu.parse(args[++i]).flagValue();
				break;
			case "--ggufRopeFix":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--ggufRopeFix requires true|false");
				ggufRopeFix = String.valueOf(cab.ml.juno.node.GgufRopeFix.parse(args[++i]));
				break;
			case "--mmap-weights":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--mmap-weights requires auto|on|off");
				mmapWeights = cab.ml.juno.node.WeightMapping.parse(args[++i]).flagValue();
				break;
			case "--session-dir":
				if (i + 1 >= args.length || args[i + 1].isBlank())
					throw new IllegalArgumentException("--session-dir requires a directory path");
				sessionDir = args[++i].strip();
				break;
			case "--prefix-cache-tokens":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--prefix-cache-tokens requires a non-negative integer");
				prefixCacheTokens = args[++i].strip();
				cab.ml.juno.kvcache.SharedPrefixOptions.parse(prefixCacheTokens);
				break;
			case "--kv-page-size":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--kv-page-size requires a positive integer");
				kvPageSize = args[++i];
				cab.ml.juno.kvcache.KvPageSizeOptions.of(Integer.parseInt(kvPageSize.strip()));
				break;
			case "--parallel":
				if (i + 1 < args.length)
					parallel = parseInt(args[++i], 1);
				break;
			case "--batch-window-ms":
				if (i + 1 < args.length)
					batchWindowMs = Long.parseLong(args[++i]);
				break;
			case "--max-bias-entries":
				maxBiasEntries = parseIntFlag(args, ++i, "--max-bias-entries");
				break;
			case "--max-choices":
				maxChoices = parseIntFlag(args, ++i, "--max-choices");
				break;
			case "--choices-stream":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--choices-stream requires interleaved or sequential");
				choicesStream = args[++i];
				break;
			case "--grammar-file":
				if (i + 1 < args.length)
					grammarFile = args[++i];
				break;
			case "--json-schema-file":
				if (i + 1 < args.length)
					jsonSchemaFile = args[++i];
				break;
		// ── LoRA ──────────────────────────────────────────────────────────
			case "--lora":
				loraMode = true;
				break;
			case "--lora-path":
				if (i + 1 < args.length)
					loraPath = args[++i];
				break;
			case "--lora-play":
				if (i + 1 < args.length)
					loraPlayPath = args[++i];
				break;
			case "--lora-serve":
				if (i + 1 < args.length)
					loraServe = args[++i];
				break;
			case "--lora-rank":
				if (i + 1 < args.length)
					loraRank = parseInt(args[++i], 8);
				break;
			case "--lora-alpha":
				if (i + 1 < args.length)
					loraAlpha = parseFloat(args[++i], -1f);
				break;
			case "--lora-lr":
				if (i + 1 < args.length)
					loraLr = parseDouble(args[++i], 1e-4);
				break;
			case "--lora-max-iters":
				if (i + 1 < args.length) {
					int n = parseInt(args[++i], 50);
					loraMaxIters = n;
					loraMaxItersQa = n;
				}
				break;
			case "--lora-loss-target-text":
				if (i + 1 < args.length)
					loraLossTargetText = parseFloat(args[++i], 1.8f);
				break;
			case "--lora-loss-target-qa":
				if (i + 1 < args.length)
					loraLossTargetQa = parseFloat(args[++i], 0.5f);
				break;
			case "--lora-steps":
				if (i + 1 < args.length)
					loraMaxIters = parseInt(args[++i], 50);
				break;
			case "--lora-steps-qa":
				if (i + 1 < args.length)
					loraMaxItersQa = parseInt(args[++i], 50);
				break;
			case "--lora-early-stop":
				if (i + 1 < args.length)
					loraEarlyStop = parseFloat(args[++i], 0.25f);
				break;
			case "--lora-targets":
				if (i + 1 < args.length) {
					loraTargets = args[++i];
					LoraProjection.parseTargets(loraTargets); // validate
				}
				break;
			case "--lora-gradient-accumulation":
				if (i + 1 < args.length) {
					loraGradientAccumulation = parseInt(args[++i], 1);
					if (loraGradientAccumulation < 1)
						throw new IllegalArgumentException("--lora-gradient-accumulation must be >= 1");
				}
				break;
			case "--lora-max-grad-norm":
				if (i + 1 < args.length) {
					loraMaxGradNorm = parseFloat(args[++i], 1.0f);
					if (loraMaxGradNorm < 0f)
						throw new IllegalArgumentException("--lora-max-grad-norm must be >= 0");
				}
				break;
			case "--lora-lr-schedule":
				if (i + 1 < args.length) {
					loraLrSchedule = args[++i];
					currentTrainingConfig(); // validate
				}
				break;
			case "--lora-warmup-steps":
				if (i + 1 < args.length)
					loraWarmupSteps = parseInt(args[++i], 0);
				break;
			case "--lora-min-lr":
				if (i + 1 < args.length)
					loraMinLr = parseDouble(args[++i], 0.0);
				break;
			case "--lora-weight-decay":
				if (i + 1 < args.length)
					loraWeightDecay = parseDouble(args[++i], 0.01);
				break;
			case "--lora-plus-ratio":
				if (i + 1 < args.length)
					loraPlusRatio = parseDouble(args[++i], 1.0);
				break;
			case "--lora-dropout":
				if (i + 1 < args.length)
					loraDropout = parseFloat(args[++i], 0f);
				break;
			case "--lora-seed":
				if (i + 1 < args.length)
					loraSeed = Long.parseLong(args[++i]);
				break;
			case "--lora-validation-split":
				if (i + 1 < args.length)
					loraValidationSplit = parseFloat(args[++i], 0f);
				break;
			case "--lora-validation-patience":
				if (i + 1 < args.length)
					loraValidationPatience = parseInt(args[++i], 0);
				break;
			case "--lora-validation-min-delta":
				if (i + 1 < args.length)
					loraValidationMinDelta = parseFloat(args[++i], 0f);
				break;
			case "--lora-mode":
				if (i + 1 < args.length)
					loraAdapterMode = args[++i];
				break;
			case "--lora-scaling":
				if (i + 1 < args.length)
					loraScaling = args[++i];
				break;
			case "--lora-init":
				if (i + 1 < args.length)
					loraInit = args[++i];
				break;
			case "--lora-chunk-tokens":
				if (i + 1 < args.length) {
					loraChunkTokens = parseInt(args[++i], LoraCorpusLimit.DEFAULT_CHUNK_TOKENS);
					LoraCorpusLimit.validateChunkTokens(loraChunkTokens);
				}
				break;
			case "--lora-max-train-tokens":
				if (i + 1 < args.length) {
					loraMaxTrainTokens = parseInt(args[++i], 0);
					LoraCorpusLimit.validateMaxTrainTokens(loraMaxTrainTokens);
				}
				break;
			case "--lora-train-device":
				if (i + 1 < args.length)
					loraTrainDevice = cab.ml.juno.node.LoraTrainDevice.normalize(args[++i]);
				break;
			case "--lora-microbatch":
				if (i + 1 < args.length)
					loraMicrobatch = cab.ml.juno.node.LoraMicrobatch.normalize(args[++i]);
				break;
			case "--profile-model":
				if (i + 1 < args.length)
					profileModel = args[++i];
				break;
			case "--profile-duplicates":
				if (i + 1 < args.length)
					profileDuplicates = args[++i];
				break;
			case "--profile-clusters":
				if (i + 1 < args.length)
					profileClusters = args[++i];
				break;
			// ─────────────────────────────────────────────────────────────────
			case "--verbose":
			case "-v":
				verbose = true;
				break;
			case "--help":
			case "-h":
				help = true;
				return;
			case "--health":
				healthMode = true;
				break;
			case HealthPortOption.FLAG:
				if (i + 1 < args.length)
					healthPort = HealthPortOption.parse(args[++i]);
				break;
			case "--api-port":
				if (i + 1 < args.length)
					apiPort = parseInt(args[++i], -1);
				break;
			case "--embeddings":
				embeddingsEnabled = true;
				break;
			case "--pooling":
				if (i + 1 >= args.length)
					throw new IllegalArgumentException("--pooling requires mean|cls|last");
				pooling = args[++i];
				PoolingMode.parse(pooling); // validate eagerly so a typo fails at startup, not on first request
				break;
			default:
				System.err.println("Unknown option: " + args[i]);
				help = true;
				return;
			}
		}
	}

	private static void printHelp() {
		System.out.println();
		System.out.println("Usage: java -jar juno-player.jar [options]");
		System.out.println();
		System.out.println("Required (one of):");
		System.out.println("  --model-path PATH          Path to GGUF model file");
		System.out.println("  --hf REPO[:QUANT]          Download/resolve a GGUF from the Hugging Face Hub");
		System.out.println("                             and use it as --model-path. Cached under");
		System.out.println("                             ~/.cache/juno/models (resume + ETag reuse); no");
		System.out.println("                             Python dependency. QUANT defaults to Q4_K_M when");
		System.out.println("                             present, else the first .gguf asset in the repo.");
		System.out.println("                             Combined with --model-path, the two must agree.");
		System.out.println();
		System.out.println("Vision (image-to-text) models:");
		System.out.println("  --mmproj-path PATH         Path to a separate mmproj GGUF holding the CLIP");
		System.out.println("                             vision encoder. Required for /v1/vision/chat —");
		System.out.println("                             real LLaVA/Qwen-VL/SmolVLM GGUF releases keep the");
		System.out.println("                             vision encoder in a separate file from the base LLM.");
		System.out.println();
		System.out.println("Prefill strategy:");
		System.out.println("  --prefill single|batched   Prefill strategy (default: batched)");
		System.out.println("                             batched: windowed GEMM — fixes vision 10-min stall");
		System.out.println("                             single:  original per-token loop (escape hatch)");
		System.out.println("  --prefill-batch N          Max prompt tokens per prefill window (default: adaptive on");
		System.out.println("                             GPU with --schedule static — sizes to cover the whole");
		System.out.println("                             prompt in one window up to a VRAM-headroom ceiling,");
		System.out.println("                             fixed 32 on CPU or --schedule continuous)");
		System.out.println("                             env JUNO_PREFILL_BATCH; use 1 for per-token batched");
		System.out.println();
		System.out.println("Speculative decoding:");
		System.out.println("  --context-shift on|off     When a request fills the context, drop the oldest tokens after the");
		System.out.println("                             system prompt and continue instead of failing (default: off; local");
		System.out.println("                             mode only; a request's x_juno_context_shift / contextShift overrides it)");
		System.out.println("  --spec-type none|ngram-simple|draft-simple  Speculative decoding (default: none)");
		System.out.println("                             env JUNO_SPEC_TYPE; ngram-simple drafts tokens from");
		System.out.println("                             an in-request ngram cache; draft-simple drafts from a");
		System.out.println("                             second --model-draft GGUF; both verify against this");
		System.out.println("                             model before emitting (--local only; no effect on");
		System.out.println("                             --parallel static batching, documentation chapter 13.8)");
		System.out.println("  --spec-ngram-n N           Ngram order for the draft cache (default: 3;");
		System.out.println("                             ngram-simple only) — env JUNO_SPEC_NGRAM_N");
		System.out.println("  --spec-ngram-m N           Max tokens drafted per verify round (default: 4;");
		System.out.println("                             both ngram-simple and draft-simple) — env JUNO_SPEC_NGRAM_M");
		System.out.println("  --model-draft PATH         Draft model GGUF for --spec-type draft-simple; must");
		System.out.println("                             share the target model's vocabulary (fails closed at");
		System.out.println("                             startup otherwise) — env JUNO_MODEL_DRAFT");
		System.out.println();
		System.out.println("Inference options:");
		System.out.println("  --gpu                      Use GPU (default, no need to set)");
		System.out.println("  --cpu                      Force to use CPU");
		System.out.println("  --threads N                CPU matmul threads per JVM (default: all processors)");
		System.out.println("                             env JUNO_THREADS; cluster nodes default to an even share");
		System.out.println("  --gpu-layers N|all|auto    GPU-resident transformer layers (default: auto)");
		System.out.println("                             env JUNO_GPU_LAYERS; auto fits until VRAM OOM");
		System.out.println("  --mmq on|off|auto          Keep " + MmqOptions.PACKED_FORMATS + " weights packed on the GPU, for");
		System.out.println("                             decode and prefill (default: auto, on wherever CUDA is present; CUDA only;");
		System.out.println("                             env JUNO_MMQ). Other formats are expanded to FP16, 2 bytes per weight, and");
		System.out.println("                             startup says so. off expands every format: a debugging baseline. LoRA");
		System.out.println("                             training ignores it");
		System.out.println("  --gpu-attention on|off|auto  GPU-resident attention kernel (measured decode/prefill throughput");
		System.out.println("                             lever, not a peer-latency claim; default: auto; CUDA only; env JUNO_GPU_ATTENTION).");
		System.out.println("                             Llama-family, Mistral, Qwen2, Phi-3 and Qwen3; Phi-2 and Qwen3-MoE run on");
		System.out.println("                             the CPU and say so at startup. Reads an FP16 KV copy, so greedy output can");
		System.out.println("                             part from off after some tokens; off is the bit-identical CPU-parity baseline");
		System.out.println("  --gpu-residency on|off|auto  Keep the decode activation on the GPU through the whole layer (norm,");
		System.out.println("                             Q/K/V, RoPE, KV append and attention with --gpu-attention on, output");
		System.out.println("                             projection and FFN): one upload per token and one download per layer");
		System.out.println("                             instead of a round trip per operation (default: auto, on wherever CUDA is present;");
		System.out.println("                             CUDA, packed weights (--mmq), LLaMA family (Qwen2 included), Phi-3 and Qwen3, one request or a batch of");
		System.out.println("                             them (--parallel, continuous schedule); elsewhere the existing path, said once only with an explicit on;");
		System.out.println("                             off keeps the op-at-a-time path; env JUNO_GPU_RESIDENCY)");
		System.out.println("  --cache-type-k f16|f32|q8_0|q4_0  K cache element type (default: f16, IEEE half floats)");
		System.out.println("                             env JUNO_CACHE_TYPE_K; f32 keeps float32 rows (2x f16's size);");
		System.out.println("                             q8_0 packs KV (~1.9x smaller than f16), q4_0 (~3.6x smaller);");
		System.out.println("                             GPU attention's KV copy uses the same type (f32 held in FP16 there);");
		System.out.println("                             q4_0 keys cost quality on some models (startup warning):");
		System.out.println("                             for a 4-bit cache use q8_0 keys with q4_0 values");
		System.out.println("  --cache-type-v f16|f32|q8_0|q4_0  V cache element type (default: f16)");
		System.out.println("                             env JUNO_CACHE_TYPE_V");
		System.out.println("  --schedule static|continuous  Serving schedule (default: static = dense KV + static micro-batch;");
		System.out.println("                             continuous = paged KV + running-set batching on local/single-shard.");
		System.out.println("                             env JUNO_SCHEDULE. Cluster/TP/PP auto-falls back to static.");
		System.out.println("  --kv-page-size N           Tokens per KV page when schedule=continuous (default: 16)");
		System.out.println("                             env JUNO_KV_PAGE_SIZE; ignored under static (dense)");
		System.out.println("  --prefix-cache-tokens N    Prompt positions of finished requests kept, so a request whose");
		System.out.println("                             prompt starts the same way skips computing that part (default: a");
		System.out.println("                             quarter of the heap, at most one context; 0 = off). Local mode; a cluster or");
		System.out.println("                             --lora-play refuses a value above 0. env JUNO_PREFIX_CACHE_TOKENS");
		System.out.println("  --mmap-weights auto|on|off on: map the model file and read the weights in place (no copy;");
		System.out.println("                             processes on one file share its pages); off: read them into");
		System.out.println("                             memory. auto (default) is on. Local, cluster, LoRA, merge");
		System.out.println("  --encoderGelu tanh|exact   GELU of the BERT encoders (embedding models, rerankers): tanh, the");
		System.out.println("                             approximation (default), or exact, the activation the models were");
		System.out.println("                             trained with. env JUNO_ENCODER_GELU");
		System.out.println("  --ggufRopeFix true|false   Correct at load, in memory, the rotary metadata of known defective");
		System.out.println("                             files (the public gte-multilingual-reranker-base); default true.");
		System.out.println("                             false refuses them. env JUNO_GGUF_ROPE_FIX");
		System.out.println("  --session-dir PATH         Directory for explicit session saves and restores over REST");
		System.out.println("                             (POST /v1/sessions/{id}/save and /restore); without it both");
		System.out.println("                             answer 400. Nothing else writes there. In a cluster each node");
		System.out.println("                             saves its own layers under its own directory. env JUNO_SESSION_DIR");
		System.out.println("  --parallel N               Static micro-batch size (default: 1, disabled);");
		System.out.println("                             under continuous, caps the running set (default cap 8 if N=1)");
		System.out.println("                             env JUNO_PARALLEL; 8 suits a local API server, keep 1 on a cluster");
		System.out.println("  --batch-window-ms M        When parallel>1, a static batch dispatches M ms after its first");
		System.out.println("                             request, or when full (default: 50); env JUNO_BATCH_WINDOW_MS");
		System.out.println("  --max-bias-entries N       Most logit_bias entries per API request (default: 300; 0 = off,");
		System.out.println("                             any entry answers 400); env JUNO_MAX_BIAS_ENTRIES");
		System.out.println("  --max-choices N            Highest n per chat completion (default: 16; 1 = off); choices");
		System.out.println("                             above --parallel queue; env JUNO_MAX_CHOICES");
		System.out.println("  --choices-stream MODE      Streaming order with n > 1: interleaved (chunks as produced,");
		System.out.println("                             each with its index; default) or sequential; env JUNO_CHOICES_STREAM");
		System.out.println("  --pType pipeline|tensor    Parallelism type (default: pipeline)");
		System.out.println("  --dtype FLOAT32|FLOAT16    Activation wire format (default: FLOAT16)");
		System.out.println("  --max-tokens N             Max generated tokens (default: 200)");
		System.out.println("  --temperature F            Sampling temperature (default: 0.7)");
		System.out.println("  --top-k N                  Top-K sampling cutoff (default: 50)");
		System.out.println("  --top-p F                  Nucleus sampling top-p (default: 0.9)");
		System.out.println("  --grammar-file PATH        GBNF grammar for constrained decoding (REPL + API)");
		System.out.println("                             env JUNO_GRAMMAR_FILE; mutually exclusive with --json-schema-file");
		System.out.println("  --json-schema-file PATH    JSON Schema (documented subset) compiled to GBNF");
		System.out.println("                             env JUNO_JSON_SCHEMA_FILE; fail-closed on unsupported keywords");
		System.out.println("  --byteOrder BE|LE          Activation codec byte order (default: BE)");
		System.out.println("                             BE = big-endian (default, hardware-validated)");
		System.out.println("                             LE = little-endian (native x86 order)");
		System.out.println("  --local                    Use in-process nodes (no forking)");
		System.out.println("  --nodes N                  Number of in-process nodes (default: 3)");
		System.out.println();
		System.out.println("LoRA fine-tuning (forces --local --nodes 1):");
		System.out.println("  --lora                     Enable LoRA fine-tuning mode");
		System.out.println("  --lora-path PATH           Adapter checkpoint file (default: <model>.lora)");
		System.out.println("  --lora-play PATH[:SCALE][,PATH[:SCALE]...]");
		System.out.println("                             Apply one or more .lora files at inference (read-only, no training);");
		System.out.println("                             scale defaults to 1.0, e.g. a.lora:0.5,b.lora:1.0");
		System.out.println("  --lora-serve NAME=PATH[:SCALE][,NAME=PATH[:SCALE]...]");
		System.out.println("                             Load .lora files that each request picks by name with");
		System.out.println("                             x_juno_loras; a request without it gets the base model");
		System.out.println("                             (plus any --lora-play adapters, which apply to every request)");
		System.out.println("  --lora-rank N              Low-rank bottleneck dimension (default: 8)");
		System.out.println("  --lora-alpha F             Scale factor alpha (default: same as rank)");
		System.out.println("  --lora-mode lora|dora|qa-lora  Adapter algorithm (default: lora)");
		System.out.println("  --lora-group-width N   QA-LoRA group width (0=auto from Q4_K/Q5_K=32, Q6_K=16)");
		System.out.println("  --lora-merge f32-preserve|source-type-projected|sidecar-only");
		System.out.println("  --lora-scaling standard|rslora  Scale formula (default: standard)");
		System.out.println("  --lora-init kaiming-uniform|legacy-normal  A init (default: kaiming-uniform)");
		System.out.println("  --lora-lr F                Adam learning rate (default: 1e-4)");
		System.out.println("  --lora-max-iters N         Max training passes per /train (default: 50)");
		System.out.println("  --lora-loss-target-text F  Stop /train when loss <= F (default: 1.8)");
		System.out.println("  --lora-loss-target-qa F    Stop /train-qa when loss <= F (default: 0.5)");
		System.out.println();
		System.out.println("  LoRA REPL commands:");
		System.out.println("    /train <text>            Fine-tune on inline text");
		System.out.println("    /train-file <path>       Fine-tune on a text file (default chunk 32; recommend 128)");
		System.out.println("    /train-qa <q> A: <a>     Fine-tune on one Q&A fact (chat template)");
		System.out.println("    /train-file-qa <path.json>  Fine-tune on JSON array of {\"Q\",\"A\"} pairs");
		System.out.println("    /save                    Save adapter checkpoint to --lora-path");
		System.out.println("    /reset                   Reinitialize adapters and delete .lora checkpoint");
		System.out.println("    /status                  Show adapter info and training stats");
		System.out.println("    /merge-hint              Explain how to bake LoRA into GGUF weights");
		System.out.println("    Regular chat input       Inference with current adapter applied");
		System.out.println();
		System.out.println("  LoRA training controls:");
		System.out.println("  --lora-max-iters N         Max training passes (default: 50)");
		System.out.println("  --lora-loss-target-text F  /train loss target (default: 1.8)");
		System.out.println("  --lora-loss-target-qa F    /train-qa loss target (default: 0.5)");
		System.out.println("  --lora-steps N             Alias for --lora-max-iters (/train cap)");
		System.out.println("  --lora-steps-qa N        Max passes for /train-qa (default: 50)");
		System.out.println("  --lora-early-stop F      Overfit guard: stop when loss < F (default: 0.25).");
		System.out.println("                           Prevents catastrophic overfitting. Set 0 to disable.");
		System.out.println("  --lora-targets SPEC      qv | all | comma keys (default: qv)");
		System.out.println("  --lora-gradient-accumulation N  Chunks per optimizer update (default: 1)");
		System.out.println("  --lora-max-grad-norm F   Global grad clip; 0=off (default: 1.0)");
		System.out.println("  --lora-lr-schedule M     constant|cosine (default: constant)");
		System.out.println("  --lora-warmup-steps N    Cosine warmup updates (default: 0)");
		System.out.println("  --lora-min-lr F          Cosine floor LR (default: 0)");
		System.out.println("  --lora-weight-decay F    AdamW A-only decay (default: 0.01)");
		System.out.println("  --lora-plus-ratio F      B/A LR ratio; 1=off (default: 1.0)");
		System.out.println("  --lora-dropout F         Train-only dropout [0,1) (default: 0)");
		System.out.println("  --lora-seed N            RNG seed (default: 42)");
		System.out.println("  --lora-validation-split F  Held-out unit fraction (default: 0)");
		System.out.println("  --lora-validation-patience N  Early-stop patience (default: 0=off)");
		System.out.println("  --lora-validation-min-delta F  Min val improvement (default: 0)");
		System.out.println("  --lora-chunk-tokens N     Truncated-BPTT window (default: 32; recommend 128 for /train-file)");
		System.out.println("  --lora-max-train-tokens N Cap supervised tokens per train; 0=unlimited (default: 0)");
		System.out.println("  --lora-train-device M    auto|gpu|cpu (default: auto; gpu fails closed if unavailable)");
		System.out.println("  --lora-microbatch N     Frozen GEMM width 1..128 (default: 8; 1=FP16 sequential)");
		System.out.println("  --profile-model ID|PATH   Embedding model (store id or GGUF): dataset report before each");
		System.out.println("                             training command, <adapter>.profile.json on save (default: off)");
		System.out.println("  --profile-duplicates M    cosine:F (pairs at cosine >= F) or top:K (default: cosine:0.95)");
		System.out.println("  --profile-clusters M      groups:auto, groups:F or kmeans:K (default: groups:auto)");
		System.out.println();
		System.out.println("Other:");
		System.out.println("  --health                   Start the health-monitor HTTP sidecar in this JVM");
		System.out.println("  --health-port N            Health sidecar port; cluster nodes report to it (default: 8081)");
		System.out.println("  --api-port N              Start REST API (local/cluster: chat; lora: train-file-qa)");
		System.out.println("                             lora: POST /v1/lora/train-file-qa , POST /v1/lora/save");
		System.out.println("  --embeddings               Enable POST /v1/embeddings on the API server (default: off)");
		System.out.println("                             local/cluster only; disabled server returns 400;");
		System.out.println("                             an embedding model (bert, nomic-bert) has it on");
		System.out.println("  --pooling M                mean|cls|last for /v1/embeddings on a chat model (default: mean);");
		System.out.println("                             an embedding model uses its own pooling");
		System.out.println("  --jfr DURATION             Java Flight Recording duration (e.g. 5m)");
		System.out.println("                             Programmatic recording; on exit extracts");
		System.out.println("                             target/metrics/metrics.json (local/lora/cluster)");
		System.out.println("  --verbose, -v              Full LoRA/train traces (default: progress bar)");
		System.out.println("  --help, -h                 Show this help");
	}

	// ── LoRA mode ─────────────────────────────────────────────────────────────

	/**
	 * LoRA fine-tuning REPL. Runs a single in-process LoraTrainingHandler that
	 * serves both inference (with LoRA delta) and training (/train commands).
	 *
	 * Adapters are persisted in a separate .lora file alongside the model. The base
	 * GGUF is never modified.
	 */
	private static void runLoraRepl() throws Exception {
		print(Color.DIM + "  Adapter file: " + loraPath + Color.RESET);
		if (loraProfiler != null) {
			print(Color.DIM + "  Profile model: " + loraProfiler.encoderId() + "  (duplicates "
					+ loraProfiler.options().duplicates() + " · clusters " + loraProfiler.options().clusters()
					+ "; report before each training command, profile on /save)" + Color.RESET);
			if (Files.exists(Path.of(loraPath)) && !loraProfiler.hasPriorProfile())
				print(Color.YELLOW + "  - " + loraPath + " has no profile yet: the profile will cover only the "
						+ "examples trained from now on" + Color.RESET);
		}

		LlamaConfig config;
		Tokenizer tokenizer;
		LoraAdapterSet adapters;
		Path adapterFile = Path.of(loraPath);
		LoraTrainingConfig trainCfg = currentTrainingConfig();
		// Explicit no-op (ROADMAP Execution rule #6): LoRA train/play never applies a
		// GGUF-embedded chat template — recorded here (reader still open) and
		// surfaced as a startup notice below, alongside the other LoRA notices.
		boolean embeddedTemplateIgnored;
		try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
			embeddedTemplateIgnored = GgufChatTemplateResolver.hasEmbeddedTemplate(reader);
			config = LlamaConfig.from(reader);
			loraModelConfig = config;
			tokenizer = GgufTokenizer.load(reader);
			if (Files.exists(adapterFile)) {
				long tLoad = System.currentTimeMillis();
				adapters = LoraAdapterSet.load(adapterFile);
				long loadMs = System.currentTimeMillis() - tLoad;
				LoraInitializer.validate(adapters, config);
				DoraInitializer.verifyFingerprints(reader, adapters);
				DoraInitializer.attachMissingDoraState(reader, config, adapters);
				QaLoraInitializer.verifyFingerprints(reader, adapters);
				commitCheckpointEvent(adapters, "load", 2, adapters.size(), loadMs, Files.size(adapterFile));
				print(Color.GREEN + "  - Loaded checkpoint: " + adapters.size() + " adapters from " + loraPath
						+ Color.RESET);
				if (!adapters.all().isEmpty()) {
					var sample = adapters.all().get(0);
					print(Color.DIM + "  checkpoint mode=" + sample.mode + " scaling=" + sample.scaling + " init="
							+ sample.initialization + " alpha=" + sample.alpha + " scale=" + sample.scale
							+ Color.RESET);
				} else if (!adapters.allQa().isEmpty()) {
					var sample = adapters.allQa().get(0);
					print(Color.DIM + "  checkpoint mode=QA_LORA groupWidth=" + sample.groupWidth + " groups="
							+ sample.groupCount + " alpha=" + sample.alpha + " scale=" + sample.scale + Color.RESET);
				}
				print(Color.YELLOW
						+ "  - Continuing on prior weights. If every reply is the same answer, run /reset before /train-qa."
						+ Color.RESET);
			} else if (trainCfg.mode() == cab.ml.juno.lora.LoraMode.DORA) {
				adapters = DoraInitializer.create(reader, config, trainCfg.targets(), trainCfg.adapterConfig(),
						new Random(loraSeed));
				print(Color.YELLOW + "  - New DoRA adapters initialised (" + adapters.size() + " total · targets="
						+ loraTargets + " · /save to persist)" + Color.RESET);
			} else if (trainCfg.mode() == cab.ml.juno.lora.LoraMode.QA_LORA) {
				adapters = QaLoraInitializer.create(reader, config, trainCfg.targets(), trainCfg.adapterConfig(),
						new Random(loraSeed), trainCfg.groupWidth(), trainCfg.mergeCapability());
				print(Color.YELLOW + "  - New QA-LoRA adapters initialised (" + adapters.size()
						+ " total · targets=" + loraTargets + " · /save to persist)" + Color.RESET);
			} else {
				adapters = LoraInitializer.create(config, trainCfg.targets(), trainCfg.adapterConfig(),
						new Random(loraSeed));
				print(Color.YELLOW + "  - New adapters initialised (" + adapters.size() + " total · targets="
						+ loraTargets + " scaling=" + trainCfg.scaling() + " init=" + trainCfg.initialization()
						+ " · /save to persist)" + Color.RESET);
			}
		}
		loraModelConfig = config;

		// Single-node ShardContext covering the full model
		ShardAssignment assignment = new ShardAssignment("lora-node", "localhost", 0, 0, config.numLayers(), true,
				true);
		ShardMap shardMap = new ShardMap("model", config.numLayers(), List.of(assignment), Instant.now());
		ShardContext ctx = ShardContext.from(assignment, config.vocabSize(), config.hiddenDim(), config.numHeads());

		print(Color.DIM + "  Loading model weights…" + Color.RESET);
		cab.ml.juno.node.LoraTrainNotices.clear();
		cab.ml.juno.node.LoraMicrobatch.apply(loraMicrobatch);
		cab.ml.juno.node.MatVec loraBackend = cab.ml.juno.node.LoraTrainDevice.selectBackend(loraTrainDevice);
		loraResolvedTrainDevice = cab.ml.juno.node.LoraTrainDevice.labelFor(loraBackend);
		if (cab.ml.juno.node.LoraTrainDevice.AUTO.equals(loraTrainDevice)
				&& "cpu".equals(loraResolvedTrainDevice))
			cab.ml.juno.node.LoraTrainNotices.add(autoCpuFallbackNotice());
		if (embeddedTemplateIgnored)
			cab.ml.juno.node.LoraTrainNotices.add(cab.ml.juno.node.LoraTrainNotices.EMBEDDED_CHAT_TEMPLATE_IGNORED);
		LoraTrainingHandler handler = LoraTrainingHandlerFactory.create(Path.of(modelPath), ctx, adapters, loraBackend);
		print(Color.GREEN + "  - Model loaded  (" + config + ")" + Color.RESET);
		print(Color.DIM + "  " + formatLoraTrainStatus(loraTrainDevice, loraResolvedTrainDevice,
				cab.ml.juno.node.LoraMicrobatch.current()) + Color.RESET);
		for (String notice : cab.ml.juno.node.LoraTrainNotices.drain()) {
			print(Color.YELLOW + "  - " + notice + Color.RESET);
		}
		print("");

		if (verbose) {
			String detectedModelType = ChatModelType.fromPath(modelPath);
			print(Color.DIM + "  [TRACE] model type (chat template key) : " + detectedModelType + Color.RESET);
			print(Color.DIM + "  [TRACE] model path                     : " + modelPath + Color.RESET);
			print(Color.DIM + "  [TRACE] LoRA rank=" + loraRank + "  alpha=" + loraAlpha
					+ "  lr=" + loraLr + "  targets=" + loraTargets + "  accum=" + loraGradientAccumulation
					+ "  max-grad-norm=" + loraMaxGradNorm + "  chunk-tokens=" + loraChunkTokens
					+ "  max-train-tokens=" + loraMaxTrainTokens + "  loss-target-text=" + loraLossTargetText
					+ "  loss-target-qa=" + loraLossTargetQa + "  max-iters=" + loraMaxIters
					+ "  max-iters-qa=" + loraMaxItersQa + "  early-stop=" + loraEarlyStop
					+ "  temperature=" + temperature + Color.RESET);
			print("");
		}

		// Wrap in LocalInferencePipeline for standard inference path
		var pipeline = LocalInferencePipeline.from(shardMap, List.of(handler), config.vocabSize(), config.hiddenDim(),
				config.numHeads());
		var kvCache = new KVCacheManager(new GpuKVCache(512L * 1024 * 1024), new CpuKVCache(4096));
		var loop = new GenerationLoop(tokenizer, Sampler.create(), pipeline, kvCache, prefillMode,
				PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.LORA_REPL, prefillBatch, true, null),
				cab.ml.juno.coordinator.SpeculativeDecodeOptions.resolve(specType, specNgramN, specNgramM));
		printSharedPrefixPolicy(loop);

		LoraAdamOptimizer optimizer = LoraAdamOptimizer.defaults(loraLr);
		int[] totalStepsTrained = { 0 };
		boolean[] dirty = { false }; // unsaved changes?
		final Object trainLock = new Object();

		SamplingParams params = samplingParamsFromCli();

		ChatHistory history = new ChatHistory();

		LoraApiServer loraApi = null;
		if (apiPort > 0) {
			String modelTypeKey = ChatModelType.fromPath(modelPath);
			LoraDatasetReport[] lastReport = { null };
			loraApi = new LoraApiServer(new LoraApiServer.Backend() {
				@Override
				public LoraTrainingLoop.TrainingResult trainFileQa(List<LoraQaFile.Pair> pairs) throws Exception {
					synchronized (trainLock) {
						LoraProfiler.Batch profiled = loraProfiler == null ? null
								: loraProfiler.before(pairs.stream().map(LoraQaFile.Pair::q).toList());
						lastReport[0] = profiled == null ? null : profiled.report();
						List<LoraTrainingLoop.TrainUnit> units = new ArrayList<>();
						for (LoraQaFile.Pair pair : pairs) {
							for (var v : LoraTrainingSequences.buildQaVariants(tokenizer, pair.q(), pair.a(),
									modelTypeKey))
								units.add(new LoraTrainingLoop.TrainUnit(v.tokens(), v.lossMask()));
						}
						int stepsBefore = optimizer.step();
						LoraTrainingConfig cfg = currentTrainingConfig();
						LoraTrainingLoop.TrainingResult result = LoraTrainingLoop.train(units, cfg, adapters, optimizer,
								(tokens, mask, tctx) -> handler.computeGradients(tokens, mask, tctx),
								(tokens, mask) -> handler.evaluateLoss(tokens, mask), loraLossTargetQa, loraMaxItersQa,
								loraEarlyStop, loraChunkTokens);
						int updates = optimizer.step() - stepsBefore;
						totalStepsTrained[0] += updates;
						if (updates > 0)
							dirty[0] = true;
						profileTrained(profiled);
						return result;
					}
				}

				@Override
				public Path save() {
					synchronized (trainLock) {
						saveAdapters(adapters, adapterFile, totalStepsTrained[0]);
						dirty[0] = false;
						return adapterFile.toAbsolutePath();
					}
				}

				@Override
				public LoraDatasetReport lastReport() {
					return lastReport[0];
				}

				@Override
				public Path profile() {
					Path p = LoraProfile.pathFor(adapterFile);
					return loraProfiler != null && Files.exists(p) ? p : null;
				}
			});
			loraApi.start(apiPort);
			print(Color.GREEN + "  LoRA API on http://localhost:" + apiPort
					+ "  (POST /v1/lora/train-file-qa , POST /v1/lora/save)" + Color.RESET);
			if (embeddingsEnabled)
				print(Color.YELLOW
						+ "  - --embeddings has no effect in lora mode; this API only serves "
						+ "/v1/lora/train-file-qa and /v1/lora/save, not /v1/embeddings" + Color.RESET);
		}

		print(Color.DIM + "Type to chat, or use /train <text>  /save  /status  /help" + Color.RESET);
		print("");

		BufferedReader stdin = new BufferedReader(new InputStreamReader(System.in));
		String line;

		while (true) {
			System.out.print(Color.CYAN_BOLD + "you" + Color.RESET + Color.YELLOW + (dirty[0] ? "*" : " ") + Color.RESET
					+ Color.CYAN_BOLD + "> " + Color.RESET);
			System.out.flush();

			line = stdin.readLine();
			if (line == null)
				break;
			line = line.strip();
			if (line.isEmpty())
				continue;

			// ── LoRA commands ──────────────────────────────────────────────
			if (line.startsWith("/")) {
				synchronized (trainLock) {
					handleLoraCommand(line, adapters, optimizer, handler, tokenizer, adapterFile, totalStepsTrained,
							dirty, history, loop);
				}
				continue;
			}

			if (line.equalsIgnoreCase("exit") || line.equalsIgnoreCase("quit")) {
				if (dirty[0]) {
					System.out
							.print(Color.YELLOW + "  Unsaved adapter changes. Save before exit? [y/N] " + Color.RESET);
					System.out.flush();
					String yn = stdin.readLine();
					if (yn != null && yn.strip().equalsIgnoreCase("y")) {
						synchronized (trainLock) {
							saveAdapters(adapters, adapterFile, totalStepsTrained[0]);
							dirty[0] = false;
						}
					}
				}
				break;
			}

			// ── Regular inference ──────────────────────────────────────────
			history.addUser(line);
			String modelType = ChatModelType.fromPath(modelPath);
			// ── [TRACE] confirm the template key used for this inference request ──
			if (verbose) {
				print(Color.DIM + "  [TRACE] inference model type (chat template): " + modelType + Color.RESET);
			}
			InferenceRequest request = InferenceRequest.ofSession(history.sessionId(), modelType, history.getMessages(),
					params, RequestPriority.NORMAL);

			System.out.print(Color.GREEN_BOLD + "bot> " + Color.RESET);
			System.out.flush();

			long start = System.currentTimeMillis();
			var consumer = streamingConsumer(verbose);
			GenerationResult result = loop.generate(request, consumer);
			history.addAssistant(result.text());

			long elapsed = System.currentTimeMillis() - start;
			System.out.println();
			System.out.printf(Color.GREEN + "     [%d tokens · %d ms · LoRA rank=%d · temperature=%.2f]" + Color.RESET
							+ "%n",
					result.generatedTokens(), elapsed, loraRank, temperature);
			System.out.println();
			activeReporters.forEach(r -> r.recordLatency(elapsed));
		}

		if (loraApi != null)
			loraApi.stop();
		loop.evictSession(history.sessionId());
		print(Color.YELLOW + "\nbye." + Color.RESET);
		stopAndExtractActiveJfr();
		System.exit(0);
	}

	private static void handleLoraCommand(String line, LoraAdapterSet adapters, LoraAdamOptimizer optimizer,
			LoraTrainingHandler handler, Tokenizer tokenizer, Path adapterFile, int[] totalSteps, boolean[] dirty,
			ChatHistory history, GenerationLoop loop) throws Exception {

		String[] parts = line.split("\\s+", 2);
		String cmd = parts[0].toLowerCase();

		switch (cmd) {

		case "/train" -> {
			if (parts.length < 2 || parts[1].isBlank()) {
				print(Color.RED + "  Usage: /train <text to learn>" + Color.RESET);
				return;
			}
			trainOnText(parts[1], adapters, optimizer, handler, tokenizer, totalSteps, dirty);
		}

		case "/train-qa" -> {
			// Format: /train-qa Q: <question> A: <answer>
			// OR two-arg form (separator is " A: "): /train-qa What is my name? A: Dima
			if (parts.length < 2 || parts[1].isBlank()) {
				print(Color.RED + "  Usage: /train-qa <question> A: <answer>" + Color.RESET);
				print(Color.RED + "  Example: /train-qa What is my name? A: Your name is Dima." + Color.RESET);
				return;
			}
			String qaSrc = parts[1].trim();
			// Strip optional leading "Q:" prefix
			if (qaSrc.toLowerCase().startsWith("q:"))
				qaSrc = qaSrc.substring(2).trim();
			int sepIdx = qaSrc.indexOf(" A: ");
			if (sepIdx < 0) {
				print(Color.RED + "  Could not find \" A: \" separator." + Color.RESET);
				print(Color.RED + "  Usage: /train-qa What is my name? A: Your name is Dima." + Color.RESET);
				return;
			}
			String question = qaSrc.substring(0, sepIdx).trim();
			String answer = qaSrc.substring(sepIdx + 4).trim();
			trainOnQA(question, answer, adapters, optimizer, handler, tokenizer, totalSteps, dirty,
					ChatModelType.fromPath(modelPath));
		}

		case "/train-file" -> {
			if (parts.length < 2 || parts[1].isBlank()) {
				print(Color.RED + "  Usage: /train-file <path>" + Color.RESET);
				return;
			}
			Path p = Path.of(parts[1].strip());
			if (!Files.exists(p)) {
				print(Color.RED + "  File not found: " + p + Color.RESET);
				return;
			}
			String text = TrainingTextFile.read(p);
			print(Color.DIM + "  Loaded: " + p.getFileName() + "  (" + text.length() + " chars)" + Color.RESET);
			trainOnText(text, adapters, optimizer, handler, tokenizer, totalSteps, dirty);
		}

		case "/train-file-qa" -> {
			if (parts.length < 2 || parts[1].isBlank()) {
				print(Color.RED + "  Usage: /train-file-qa <path.json>" + Color.RESET);
				print(Color.RED + "  JSON array of {\"Q\":\"...\",\"A\":\"...\"} objects" + Color.RESET);
				return;
			}
			Path p = Path.of(parts[1].strip());
			List<LoraQaFile.Pair> pairs;
			try {
				pairs = LoraQaFile.load(p);
			} catch (IllegalArgumentException e) {
				print(Color.RED + "  " + e.getMessage() + Color.RESET);
				return;
			}
			print(Color.DIM + "  Loaded: " + p.getFileName() + "  (" + pairs.size() + " Q&A pair(s))"
					+ Color.RESET);
			trainOnQaPairs(pairs, adapters, optimizer, handler, tokenizer, totalSteps, dirty,
					ChatModelType.fromPath(modelPath));
		}

		case "/save" -> saveAdapters(adapters, adapterFile, totalSteps[0]);

		case "/reset" -> {
			System.out.print(Color.YELLOW
					+ "  Reset adapters and delete checkpoint on disk? All training will be lost. [y/N] "
					+ Color.RESET);
			System.out.flush();
			String yn = new BufferedReader(new InputStreamReader(System.in)).readLine();
			if (yn != null && yn.strip().equalsIgnoreCase("y")) {
				LoraTrainingConfig cfg = currentTrainingConfig();
				LoraAdapterSet fresh;
				try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
					if (cfg.mode() == cab.ml.juno.lora.LoraMode.DORA)
						fresh = DoraInitializer.create(reader, loraModelConfig, cfg.targets(), cfg.adapterConfig(),
								new Random(loraSeed));
					else if (cfg.mode() == cab.ml.juno.lora.LoraMode.QA_LORA)
						fresh = QaLoraInitializer.create(reader, loraModelConfig, cfg.targets(), cfg.adapterConfig(),
								new Random(loraSeed), cfg.groupWidth(), cfg.mergeCapability());
					else
						fresh = LoraInitializer.create(loraModelConfig, cfg.targets(), cfg.adapterConfig(),
								new Random(loraSeed));
				}
				int n = adapters.resetFrom(fresh, new Random(loraSeed));
				optimizer.reset();
				totalSteps[0] = 0;
				// Drop prior chat turns + KV blocks; otherwise the model echoes
				// memorized answers still present in the conversation context.
				String oldSession = history.clear();
				loop.evictSession(oldSession);
				dirty[0] = false;
				boolean deleted = false;
				try {
					deleted = Files.deleteIfExists(adapterFile);
				} catch (IOException e) {
					print(Color.RED + "  - Memory reset, but failed to delete " + adapterFile + ": " + e.getMessage()
							+ Color.RESET);
					print(Color.YELLOW + "  Remove the file manually or the old checkpoint will reload next time."
							+ Color.RESET);
				}
				if (loraProfiler != null) {
					loraProfiler.reset();
					Path profile = LoraProfile.pathFor(adapterFile);
					try {
						if (Files.deleteIfExists(profile))
							print(Color.DIM + "  Deleted profile: " + profile + Color.RESET);
					} catch (IOException e) {
						print(Color.RED + "  - Failed to delete " + profile + ": " + e.getMessage() + Color.RESET);
					}
				}
				print(Color.GREEN + "  - Adapters reinitialised (" + n + " · targets=" + loraTargets + ")"
						+ Color.RESET);
				if (deleted)
					print(Color.DIM + "  Deleted checkpoint: " + adapterFile + Color.RESET);
				else if (!Files.exists(adapterFile))
					print(Color.DIM + "  No checkpoint file to delete." + Color.RESET);
				print(Color.DIM + "  Chat history cleared (fresh session). Use /save to write a new checkpoint."
						+ Color.RESET);
			}
		}

		case "/status" -> {
			long adapterBytes = adapters.all().stream().mapToLong(a -> (a.a().length + a.b().length) * 4L).sum();
			var sample = adapters.all().isEmpty() ? null : adapters.all().get(0);
			print("");
			print(Color.CYAN_BOLD + "  LoRA status" + Color.RESET);
			print("  ─────────────────────────────────");
			print("  adapters  : " + adapters.size() + "  (targets=" + loraTargets + ")");
			if (sample != null) {
				print("  mode      : " + sample.mode + "  ·  scaling=" + sample.scaling + "  ·  init="
						+ sample.initialization);
				print("  rank      : " + sample.rank);
				print("  alpha     : " + sample.alpha + "  (effective scale = " + sample.scale + ")");
			} else {
				print("  rank      : " + loraRank);
				print("  alpha     : " + loraAlpha);
			}
			print("  accum     : " + loraGradientAccumulation + "  ·  max-grad-norm=" + loraMaxGradNorm);
			print("  parameters: " + (adapterBytes / 4) + "  (" + (adapterBytes / 1024) + " KB)");
			print("  trained   : " + totalSteps[0] + " optimizer updates");
			print("  checkpoint: " + adapterFile + (dirty[0] ? "  " + Color.YELLOW + "[unsaved]" + Color.RESET : ""));
			print("  lr        : " + loraLr + "  ·  optimizer step = " + optimizer.step());
			print("");
		}

		case "/merge-hint" -> {
			print("");
			print(Color.CYAN_BOLD + "  Merging LoRA into base weights" + Color.RESET);
			print("  ─────────────────────────────────────────────────────────────");
			print("  Juno now includes a native merge tool. After /save, run:");
			print("");
			print("    ./juno merge --model-path " + modelPath);
			print("");
			print("  This copies the GGUF, bakes W_merged = W + (alpha/rank)·B·A");
			print("  for every adapted projection, re-quantises to the original");
			print("  format (Q4_K, Q8_0, F16, …), and writes a standalone GGUF");
			print("  that needs no .lora sidecar at inference time.");
			print("");
			print("  Optional flags:");
			print("    --lora-path PATH     (default: " + adapterFile + ")");
			print("    --output PATH        (default: <model>-merged.gguf)");
			print("    --heap SIZE          (default: 4g — match your model size)");
			print("");
			print("  Run merged model with:  ./juno local --model-path <model>-merged.gguf");
			print("");
		}

		case "/help" -> {
			print("");
			print(Color.CYAN_BOLD + "  LoRA REPL commands" + Color.RESET);
			print("  /train-qa <q> A: <a>  Fine-tune on a Q&A pair in the correct chat format  ← USE THIS");
			print("  /train-file-qa <path.json>  Fine-tune on many Q&A pairs from a JSON file (one loop)");
			print("  /train <text>          Fine-tune on raw text (no chat template applied)");
			print("  /train-file <path>     Fine-tune on a text file (default chunk 32; recommend --lora-chunk-tokens 128)");
			print("  /save                  Save adapter to " + adapterFile);
			print("  /reset                 Reinitialise adapters, clear chat history, delete checkpoint");
			print("  /status                Show adapter info and training statistics");
			print("  /merge-hint            Explain how to bake adapters into model weights");
			print("  Regular input          Chat using the current adapter for inference");
			print("");
			print("  " + Color.YELLOW + "TIP:" + Color.RESET
					+ " Use /train-qa or /train-file-qa for factual recall (names, dates, preferences).");
			print("       /train is for style/vocabulary adaptation.");
			print("");
		}

		default -> print(Color.RED + "  Unknown command: " + cmd + "  (type /help for commands)" + Color.RESET);
		}
	}

	/**
	 * Fine-tune on a question/answer pair using the model's own chat template.
	 *
	 * <p>
	 * This is the correct way to teach the model factual recall. The training text
	 * is formatted with the same Zephyr/phi3/llama3/... template that the model
	 * sees during inference, so the LoRA adapters learn the right token
	 * distribution. Using {@code /train} with raw text produces no effect on
	 * question-answering because the training context (plain sentence) doesn't
	 * match the inference context (chat-templated question+answer).
	 *
	 * <p>
	 * Generates multiple phrasings of the question automatically to avoid the model
	 * overfitting to a single exact wording.
	 */
	private static void trainOnQA(String question, String answer, LoraAdapterSet adapters, LoraAdamOptimizer optimizer,
			LoraTrainingHandler handler, Tokenizer tokenizer, int[] totalSteps, boolean[] dirty, String modelType)
			throws Exception {
		trainOnQaPairs(List.of(new LoraQaFile.Pair(question, answer)), adapters, optimizer, handler, tokenizer,
				totalSteps, dirty, modelType);
	}

	/**
	 * Fine-tune on one or more Q&amp;A pairs in a single training loop. Each pair is
	 * expanded to four chat-templated phrasings with completion-only loss.
	 */
	private static void trainOnQaPairs(List<LoraQaFile.Pair> pairs, LoraAdapterSet adapters,
			LoraAdamOptimizer optimizer, LoraTrainingHandler handler, Tokenizer tokenizer, int[] totalSteps,
			boolean[] dirty, String modelType) throws Exception {
		if (pairs == null || pairs.isEmpty()) {
			print(Color.YELLOW + "  No Q&A pairs to train." + Color.RESET);
			return;
		}

		// Echo pairs BEFORE training starts — catches typos.
		print("");
		for (int i = 0; i < pairs.size(); i++) {
			LoraQaFile.Pair p = pairs.get(i);
			print(Color.CYAN_BOLD + "  [" + (i + 1) + "] Q: " + Color.RESET + p.q());
			print(Color.CYAN_BOLD + "      A: " + Color.RESET + p.a());
		}
		print(Color.DIM + "  (check spelling above — typos in Q won't match inference phrasing)" + Color.RESET);
		print("");

		var first = LoraTrainingSequences.buildQa(tokenizer, pairs.get(0).q(), pairs.get(0).a(), modelType);
		int answerPreds = first.predictionCount();
		int totalPreds = Math.max(0, first.tokens().length - 1);
		int variantCount = pairs.size() * 4;

		print(Color.DIM + "  Formatted as " + variantCount + " Q&A variant(s) from " + pairs.size()
				+ " pair(s)  ·  model type: " + modelType + "  ·  completion-only loss (sample "
				+ answerPreds + "/" + totalPreds + " positions)" + Color.RESET);
		if (verbose) {
			print(Color.DIM + "  loss-target=" + loraLossTargetQa + "  max-iters=" + loraMaxItersQa
					+ "  early-stop=" + loraEarlyStop
					+ "  (tune with --lora-loss-target-qa F  --lora-max-iters N  --lora-early-stop F)" + Color.RESET);
		}
		print("");

		LoraProfiler.Batch profiled = profileBefore(pairs.stream().map(LoraQaFile.Pair::q).toList());
		if (profiled == PROFILE_FAILED)
			return;
		List<LoraTrainingLoop.TrainUnit> units = new ArrayList<>();
		for (LoraQaFile.Pair pair : pairs) {
			for (var v : LoraTrainingSequences.buildQaVariants(tokenizer, pair.q(), pair.a(), modelType))
				units.add(new LoraTrainingLoop.TrainUnit(v.tokens(), v.lossMask()));
		}
		trainOnUnits(units, adapters, optimizer, handler, totalSteps, dirty, loraLossTargetQa, loraMaxItersQa, "qa",
				loraChunkTokens);
		profileTrained(profiled);
	}

	private static final LoraProfiler.Batch PROFILE_FAILED = new LoraProfiler.Batch(List.of(), List.of(), null);

	/**
	 * With {@code --profile-model}: embeds the examples and prints and writes the dataset report. Null without the
	 * flag; {@link #PROFILE_FAILED} (already reported) when embedding fails, so the command trains nothing rather
	 * than leave the examples out of the profile.
	 */
	static LoraProfiler.Batch profileBefore(List<String> examples) {
		if (loraProfiler == null || examples.isEmpty())
			return null;
		try {
			LoraProfiler.Batch b = loraProfiler.before(examples);
			if (b.report() != null) {
				for (String l : b.report().summary(5))
					print(Color.DIM + "  " + l + Color.RESET);
				print(Color.DIM + "  Report -> " + LoraDatasetReport.pathFor(Path.of(loraPath)) + Color.RESET);
			}
			return b;
		} catch (IOException | RuntimeException e) {
			print(Color.RED + "  Training not started: the profile model could not embed the examples: "
					+ e.getMessage() + Color.RESET);
			return PROFILE_FAILED;
		}
	}

	static void profileTrained(LoraProfiler.Batch b) {
		if (loraProfiler != null && b != null && b != PROFILE_FAILED)
			loraProfiler.trained(b);
	}

	/**
	 * Validates the profile flags and opens the profiler before any model loads: LoRA training only; the model must
	 * be an embedding model; an existing profile must come from the same one.
	 */
	private static void openProfilerOrExit() {
		boolean defaults = profileDuplicates.equals(LoraProfileOptions.DEFAULT_DUPLICATES)
				&& profileClusters.equals(LoraProfileOptions.DEFAULT_CLUSTERS);
		if (profileModel == null) {
			if (!defaults) {
				System.err.println("ERROR: --profile-duplicates and --profile-clusters need --profile-model");
				System.exit(1);
			}
			return;
		}
		if (!loraMode) {
			System.err.println("ERROR: --profile-model profiles a training set and applies to ./juno lora only "
					+ "(training); it has no effect on inference, --lora-play or the cluster");
			System.exit(1);
		}
		try {
			LoraProfileOptions options = LoraProfileOptions.defaults().withDuplicates(profileDuplicates)
					.withClusters(profileClusters).withSeed(loraSeed);
			Path encoder = LoraProfiler.resolve(profileModel, System.out);
			loraProfiler = LoraProfiler.open(encoder, Path.of(loraPath), options);
		} catch (IllegalArgumentException | cab.ml.juno.node.UnsupportedModelException e) {
			System.err.println("ERROR: " + e.getMessage());
			System.exit(1);
		} catch (IOException e) {
			System.err.println("ERROR: --profile-model " + profileModel + ": " + e.getMessage());
			System.exit(1);
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			System.exit(1);
		}
	}

		/**
	 * Tokenize {@code text}, split into chunks, and run loss-target training: repeat
	 * one gradient step per chunk until loss drops below {@code lossTarget} or
	 * {@code maxIters} passes are exhausted.
	 */
	private static void trainOnText(String text, LoraAdapterSet adapters, LoraAdamOptimizer optimizer,
			LoraTrainingHandler handler, Tokenizer tokenizer, int[] totalSteps, boolean[] dirty) throws Exception {
		trainOnText(text, adapters, optimizer, handler, tokenizer, totalSteps, dirty, loraLossTargetText,
				loraMaxIters, "text");
	}

	private static void trainOnText(String text, LoraAdapterSet adapters, LoraAdamOptimizer optimizer,
			LoraTrainingHandler handler, Tokenizer tokenizer, int[] totalSteps, boolean[] dirty, float lossTarget,
			int maxIters, String logLabel) throws Exception {

		// encode() already prepends BOS when the GGUF says so — do not prepend again.
		// A second BOS makes training OOD vs inference and yields garbage after /train.
		int[] allTokens = tokenizer.encode(text);
		if (allTokens.length < 2) {
			print(Color.YELLOW + "  Input too short to train on (need ≥ 2 tokens)." + Color.RESET);
			return;
		}
		LoraProfiler.Batch profiled = profileBefore(LoraProfiler.textExamples(text));
		if (profiled == PROFILE_FAILED)
			return;
		var seq = new LoraTrainingSequences.MaskedSequence(allTokens, LoraTrainingSequences.allTrueMask(allTokens.length),
				text);
		trainOnMasked(seq, adapters, optimizer, handler, totalSteps, dirty, lossTarget, maxIters, logLabel);
		profileTrained(profiled);
	}

	/**
	 * Build a document-level unit (optionally corpus-capped) and run loss-target
	 * training with optional skip when the loaded adapters are already at the
	 * target (avoids one more Adam step that deepens mode collapse).
	 */
	private static void trainOnMasked(LoraTrainingSequences.MaskedSequence seq, LoraAdapterSet adapters,
			LoraAdamOptimizer optimizer, LoraTrainingHandler handler, int[] totalSteps, boolean[] dirty,
			float lossTarget, int maxIters, String logLabel) throws Exception {
		List<LoraTrainingLoop.TrainUnit> units = LoraCorpusLimit.limitDocument(seq.tokens(), seq.lossMask(),
				loraChunkTokens, loraMaxTrainTokens, loraSeed);
		if (units.isEmpty()) {
			print(Color.YELLOW + "  No trainable (completion) tokens in this example." + Color.RESET);
			return;
		}
		if (loraMaxTrainTokens > 0 && units.size() > 1) {
			int cappedPred = 0;
			for (var u : units)
				for (boolean m : u.lossMask())
					if (m)
						cappedPred++;
			print(Color.DIM + "  Corpus cap: max-train-tokens=" + loraMaxTrainTokens + " → " + units.size()
					+ " chunk unit(s), " + cappedPred + " supervised (seed=" + loraSeed + ")" + Color.RESET);
		}
		trainOnUnits(units, adapters, optimizer, handler, totalSteps, dirty, lossTarget, maxIters, logLabel,
				loraChunkTokens);
	}

	private static void trainOnUnits(List<LoraTrainingLoop.TrainUnit> units, LoraAdapterSet adapters,
			LoraAdamOptimizer optimizer, LoraTrainingHandler handler, int[] totalSteps, boolean[] dirty,
			float lossTarget, int maxIters, String logLabel, int chunkTokens) throws Exception {
		LoraTrainingConfig cfg = currentTrainingConfig();
		int predCount = 0;
		int tokenCount = 0;
		for (var u : units) {
			tokenCount += u.tokens().length;
			for (boolean m : u.lossMask())
				if (m)
					predCount++;
		}

		print("");
		System.out.printf(
				"  %sTraining%s  rank=%d · lr=%s · schedule=%s · dropout=%s · plus=%s · decay=%s · targets=%s · accum=%d · max-norm=%s · chunk=%d · target=%.2f · max %d pass(es) · %d unit(s) · %d tokens · %d supervised%n",
				Color.CYAN_BOLD, Color.RESET, loraRank, loraLr, loraLrSchedule, loraDropout, loraPlusRatio,
				loraWeightDecay, loraTargets, loraGradientAccumulation, loraMaxGradNorm, chunkTokens, lossTarget,
				maxIters, units.size(), tokenCount, predCount);
		print("  " + "─".repeat(62));

		// Probe with forward-only eval — skip updates if already at target.
		float probeLoss = LoraTrainingLoop.evaluateUnits(units, (tokens, mask) -> handler.evaluateLoss(tokens, mask),
				chunkTokens);
		if (!Float.isNaN(probeLoss) && probeLoss <= lossTarget) {
			System.out.printf(
					"  %sAlready at target%s  loss=%.4f ≤ %.2f on current adapters — skipped updates.%n",
					Color.YELLOW, Color.RESET, probeLoss, lossTarget);
			System.out.printf(
					"  %s  If every chat reply is the same memorized answer, run /reset then /train-qa again.%s%n%n",
					Color.YELLOW, Color.RESET);
			return;
		}

		int stepsBefore = optimizer.step();
		long trainStart = System.currentTimeMillis();
		long[] lastPassAt = { trainStart };
		float[] baselineLoss = { Float.NaN };
		long[] baselineAtMs = { 0L };
		LoraTrainingLoop.TrainingResult result = LoraTrainingLoop.train(units, cfg, adapters, optimizer,
				(tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx),
				(tokens, mask) -> handler.evaluateLoss(tokens, mask), lossTarget, maxIters, loraEarlyStop, chunkTokens,
				(pass, trainLoss, valLoss, optUpdates) -> {
					long now = System.currentTimeMillis();
					long passMs = Math.max(1L, now - lastPassAt[0]);
					lastPassAt[0] = now;
					if (verbose) {
						if (Float.isFinite(valLoss))
							System.out.printf(
									"  [train-%s] iter=%2d  loss=%.4f  val=%.4f  target=%.2f  updates=%d  %dms%n",
									logLabel, pass, trainLoss, valLoss, lossTarget, optUpdates, passMs);
						else
							System.out.printf("  [train-%s] iter=%2d  loss=%.4f  target=%.2f  updates=%d  %dms%n",
									logLabel, pass, trainLoss, lossTarget, optUpdates, passMs);
						return;
					}
					if (pass == LoraTrainProgressBar.BASELINE_PASS && Float.isFinite(trainLoss)
							&& !Float.isFinite(baselineLoss[0])) {
						baselineLoss[0] = trainLoss;
						baselineAtMs[0] = now;
					}
					long sinceBaseline = baselineAtMs[0] > 0L ? Math.max(0L, now - baselineAtMs[0]) : 0L;
					System.out.print(LoraTrainProgressBar.render(pass, trainLoss, lossTarget, baselineLoss[0], passMs,
							sinceBaseline));
					System.out.flush();
				});
		long totalMs = System.currentTimeMillis() - trainStart;
		if (!verbose) {
			if (result.passCount() > 0) {
				long avgPassMs = Math.max(1L, totalMs / Math.max(1, result.passCount()));
				float base = Float.isFinite(baselineLoss[0]) ? baselineLoss[0] : result.finalTrainLoss();
				// Training finished: ETA 0; percent from loss vs target (100% when target met).
				System.out.print(LoraTrainProgressBar.render(result.passCount(), result.finalTrainLoss(), lossTarget,
						base, avgPassMs, 0L));
			}
			System.out.println();
		}

		float lastLoss = result.finalTrainLoss();
		String doneLabel = switch (result.stopReason()) {
		case TARGET_REACHED -> Color.GREEN + "target reached" + Color.RESET;
		case PATIENCE_EXHAUSTED -> Color.YELLOW + "validation patience exhausted" + Color.RESET;
		case LOW_LOSS_GUARD -> Color.YELLOW + "stopped early (overfit guard)" + Color.RESET;
		case MAX_ITERATIONS -> Color.YELLOW + "max iters reached" + Color.RESET;
		default -> Color.YELLOW + result.stopReason().name() + Color.RESET;
		};
		System.out.printf(
				"  %s  train-loss=%.4f  val-loss=%s  best-pass=%s  passes=%d  opt-updates=%d  lrA=%s  lrB=%s  %ds total  · /save to persist%n",
				doneLabel, lastLoss,
				Float.isFinite(result.finalValidationLoss()) ? String.format("%.4f", result.finalValidationLoss()) : "n/a",
				result.bestPass() >= 0 ? Integer.toString(result.bestPass()) : "n/a", result.passCount(),
				result.optimizerUpdateCount(),
				Double.isFinite(optimizer.lastLearningRateA()) ? String.format("%.2e", optimizer.lastLearningRateA())
						: "n/a",
				Double.isFinite(optimizer.lastLearningRateB()) ? String.format("%.2e", optimizer.lastLearningRateB())
						: "n/a",
				totalMs / 1000);
		if (result.validationWarning() != null)
			print(Color.YELLOW + "  " + result.validationWarning() + Color.RESET);
		if (Float.isFinite(lastLoss) && lastLoss < 0.1f) {
			System.out.printf("  %sWARNING: loss=%.4f — adapter is severely overfit.%s%n", Color.RED, lastLoss,
					Color.RESET);
			System.out.printf("  %s  The model will generate garbage until you /reset adapters.%s%n%n", Color.RED,
					Color.RESET);
		} else if (Float.isFinite(lastLoss) && lastLoss < 0.5f
				&& result.stopReason() != LoraTrainingLoop.StopReason.LOW_LOSS_GUARD
				&& result.stopReason() != LoraTrainingLoop.StopReason.TARGET_REACHED) {
			System.out.printf("  %sloss < 0.5 — consider stopping here. More passes risk overfitting.%s%n%n",
					Color.YELLOW, Color.RESET);
		} else if (result.stopReason() == LoraTrainingLoop.StopReason.MAX_ITERATIONS) {
			System.out.printf("  %sloss=%.4f still above target=%.2f — raise --lora-max-iters or the target.%s%n%n",
					Color.YELLOW, lastLoss, lossTarget, Color.RESET);
		} else {
			System.out.println();
		}

		totalSteps[0] += Math.max(0, result.optimizerUpdateCount() - stepsBefore);
		if (result.passCount() > 0)
			dirty[0] = true;
	}

	/** Normalize, clip, Adam-step, and emit one JFR event for an accumulation group. */
	private static float applyLoraOptimizerUpdate(LoraAdapterSet adapters, LoraAdamOptimizer optimizer,
			LoraGradientBatch batch, int numTokens) {
		LoraMetricsIdentity identity = currentTrainingConfig().metricsIdentity();
		LoraTrainEvent event = new LoraTrainEvent();
		event.begin();
		identity.apply(event);
		event.step = optimizer.step() + 1;
		event.numTokens = numTokens;
		event.chunkCount = batch.chunkCount();
		event.predictionCount = batch.predictionCount();
		event.forwardMs = batch.forwardMs();
		event.backwardMs = batch.backwardMs();
		batch.timing().apply(event);

		LoraGradients.PrepResult prep = LoraGradients.prepare(adapters, batch.predictionCount(), loraMaxGradNorm);
		event.globalGradNorm = (float) prep.globalNorm();
		event.clipScale = prep.scale();
		event.clipped = prep.clipped();

		long t0 = System.currentTimeMillis();
		optimizer.step(adapters);
		event.optimizerMs = System.currentTimeMillis() - t0;

		float mean = batch.meanLoss();
		event.loss = mean;
		event.totalMs = event.forwardMs + event.backwardMs + event.optimizerMs;
		event.commit();

		if (identity.algorithm.equals("dora"))
			LoraTrainingLoop.commitNormRefresh(identity, adapters, "post-step", 0L);

		return mean;
	}

	private static void saveAdapters(LoraAdapterSet adapters, Path path, int stepsTrained) {
		try {
			Files.createDirectories(path.getParent() != null ? path.getParent() : Path.of("."));
			long t0 = System.currentTimeMillis();
			adapters.save(path);
			long ms = System.currentTimeMillis() - t0;
			long bytes = Files.size(path);
			commitCheckpointEvent(adapters, "save", 2, adapters.size(), ms, bytes);
			long kb = bytes / 1024;
			print(Color.GREEN + "  - Saved → " + path + "  (" + adapters.size() + " adapters · " + kb + " KB" + "  · "
					+ stepsTrained + " steps trained)" + Color.RESET);
			if (loraProfiler != null) {
				Path profile = loraProfiler.writeProfile();
				if (profile != null) {
					LoraProfile p = loraProfiler.profile();
					print(Color.GREEN + "  - Profile → " + profile + "  (" + p.encoderId() + " · " + p.exampleCount()
							+ " examples · spread mean "
							+ String.format(java.util.Locale.ROOT, "%.3f, p10 %.3f", p.spreadMean(), p.spreadP10())
							+ ")" + Color.RESET);
				}
			}
		} catch (IOException e) {
			print(Color.RED + "  - Save failed: " + e.getMessage() + Color.RESET);
		}
	}

	private static void commitCheckpointEvent(LoraAdapterSet adapters, String operation, int version, int entryCount,
			long durationMs, long bytes) {
		LoraMetricsIdentity identity = LoraMetricsIdentity.fromAdapterSet(adapters,
				loraModelConfig != null ? loraModelConfig.architecture() : "",
				loraResolvedTrainDevice);
		LoraCheckpointEvent ev = new LoraCheckpointEvent();
		ev.begin();
		identity.apply(ev);
		ev.operation = operation;
		ev.version = version;
		ev.entryCount = entryCount;
		ev.durationMs = durationMs;
		ev.bytes = bytes;
		ev.commit();
	}

	private static String describePlayEntries(List<cab.ml.juno.lora.LoraPlaySpec.Entry> entries) {
		StringBuilder sb = new StringBuilder();
		for (int i = 0; i < entries.size(); i++) {
			if (i > 0)
				sb.append(", ");
			var e = entries.get(i);
			sb.append(e.path()).append(" (scale ").append(e.scale()).append(')');
		}
		return sb.toString();
	}

	private static void commitPlaybackEvent(LoraAdapterSet adapters, long loadMs) {
		LoraMetricsIdentity identity = LoraMetricsIdentity.fromAdapterSet(adapters,
				loraModelConfig != null ? loraModelConfig.architecture() : "",
				loraResolvedTrainDevice);
		LoraPlaybackEvent ev = new LoraPlaybackEvent();
		ev.begin();
		identity.apply(ev);
		ev.adapterCount = adapters != null ? adapters.size() : 0;
		ev.loadMs = loadMs;
		ev.commit();
	}

	/** Derive a .lora path from the model path (same dir, same stem). */
	private static String deriveLoraPath(String mp) {
		Path p = Path.of(mp);
		String name = p.getFileName().toString();
		int dot = name.lastIndexOf('.');
		String stem = dot > 0 ? name.substring(0, dot) : name;
		Path parent = p.getParent();
		return (parent != null ? parent.resolve(stem) : Path.of(stem)) + ".lora";
	}

	/** Plain-language LoRA train device / microbatch status after weight load. */
	static String formatLoraTrainStatus(String requested, String resolved, int microbatch) {
		String deviceLabel = switch (resolved) {
		case "cuda" -> "CUDA";
		case "rocm" -> "ROCm";
		default -> "CPU";
		};
		String autoNote = cab.ml.juno.node.LoraTrainDevice.AUTO.equals(requested) ? " (auto-selected)" : "";
		return "Training on " + deviceLabel + autoNote + " · microbatch size " + microbatch;
	}

	/** Why {@code --lora-train-device=auto} resolved to CPU, plus the speed consequence. */
	private static String autoCpuFallbackNotice() {
		if (!useGpu)
			return cab.ml.juno.node.LoraTrainNotices.AUTO_CPU_DISABLED;
		boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
		if (!gpuAvailable)
			return cab.ml.juno.node.LoraTrainNotices.AUTO_CPU_UNAVAILABLE;
		int dev = Math.max(0, Integer.getInteger("juno.gpu.device", Integer.getInteger("juno.cuda.device", 0)));
		int devCount = CudaAvailability.isAvailable() ? CudaAvailability.deviceCount()
				: RocmAvailability.deviceCount();
		if (dev >= devCount)
			return cab.ml.juno.node.LoraTrainNotices.AUTO_CPU_BAD_DEVICE;
		return cab.ml.juno.node.LoraTrainNotices.AUTO_CPU_UNAVAILABLE;
	}

	// ── JFR local mode ────────────────────────────────────────────────────────

	/**
	 * Starts a programmatic JFR recording for LoRA mode (parity with
	 * {@link #startLocalJfr}), runs the LoRA REPL, and extracts metrics on exit.
	 */
	private static void startLoraJfr() throws Exception {
		startProgrammaticJfr();
		runLoraRepl(); // extracts via stopAndExtractActiveJfr() before System.exit
	}

	/**
	 * Starts a programmatic JFR recording, runs the local REPL, and once the
	 * recording period expires automatically extracts and prints metrics JSON.
	 *
	 * <p>Uses {@code jdk.jfr.Recording} so the JFR lifecycle is fully managed
	 * in-process — no JVM flags required. Metrics are extracted synchronously on
	 * REPL quit; a platform-thread shutdown hook covers Ctrl-C / abrupt exit.
	 */
	private static void startLocalJfr() throws Exception {
		startProgrammaticJfr();
		runLocalRepl(); // extracts via stopAndExtractActiveJfr() before System.exit
	}

	/**
	 * A recording that cannot say which settings produced it cannot be published as a
	 * comparison against another run, so an unresolved settings file is reported rather
	 * than quietly swapped for the JDK's stock one.
	 */
	private static void warnIfJfrSettingsUnresolved() {
		if (!JunoJfrSettings.resolved())
			print(Color.YELLOW + "  ! " + JunoJfrSettings.RESOURCE_NAME + " not found — recording under the JDK "
					+ JunoJfrSettings.fallbackName() + " settings. This run is not comparable with one taken "
					+ "under the Juno settings; set -D" + JunoJfrSettings.SETTINGS_PROPERTY
					+ "=<path> to name it explicitly." + Color.RESET + "\n");
	}

	private static void startProgrammaticJfr() throws Exception {
		String modelName = Path.of(modelPath).getFileName().toString();
		String modelStem = modelName.contains(".") ? modelName.substring(0, modelName.lastIndexOf('.')) : modelName;
		String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"));
		String jfrFileName = "juno-" + modelStem + "-" + timestamp + ".jfr";
		Path jfrFile = Path.of(jfrFileName);

		Duration duration = parseJfrDuration(jfrDuration);
		// One settings file for every recording this project takes, so two runs differ
		// by the code under test and not by their instrumentation overhead. It keeps
		// native-thread stack sampling at the stock interval: tightening that was behind
		// a JfrSamplerThread ShouldNotReachHere() crash observed under --gpu --mmq on
		// --lora-play (a JDK JFR bug suspending a thread mid Panama-FFI downcall).
		warnIfJfrSettingsUnresolved();
		Recording rec = new Recording(JunoJfrSettings.configuration());
		// Redundant when the Juno settings resolved — they name every juno.* event —
		// but this event is off by default, so it still has to be asked for on the
		// stock-configuration fallback path.
		rec.enable("juno.GrammarConstrained");
		rec.setDuration(duration);
		rec.setDestination(jfrFile);
		rec.start();

		activeJfrRecording = rec;
		activeJfrFile = jfrFile;
		activeJfrModelStem = modelStem;
		activeJfrModelFilename = modelName;
		jfrExtracted = false;

		print(Color.YELLOW + "  ⏱ JFR recording started — duration=" + jfrDuration
				+ "  output=" + jfrFileName + "  settings=" + JunoJfrSettings.describe() + Color.RESET + "\n");

		// Platform thread: virtual-thread shutdown hooks can be skipped during JVM teardown.
		Runtime.getRuntime().addShutdownHook(new Thread(() -> stopAndExtractActiveJfr(), "juno-jfr-extract"));
	}

	/**
	 * Stop the active recording (if any), dump the file, and print metrics once.
	 * Safe to call from the REPL quit path and from a shutdown hook.
	 */
	private static void stopAndExtractActiveJfr() {
		synchronized (jfrLock) {
			if (jfrExtracted)
				return;
			Recording rec = activeJfrRecording;
			Path jfrFile = activeJfrFile;
			String stem = activeJfrModelStem;
			String filename = activeJfrModelFilename;
			if (rec == null || jfrFile == null)
				return;
			jfrExtracted = true;
			try {
				if (rec.getState() == RecordingState.RUNNING)
					rec.stop();
			} catch (Exception e) {
				System.err.println("JFR stop failed: " + e.getMessage());
			}
			try {
				Thread.sleep(200);
			} catch (InterruptedException ignored) {
				Thread.currentThread().interrupt();
			}
			try {
				extractAndPrintJfrMetrics(jfrFile, stem != null ? stem : "model",
						filename != null ? filename : "model.gguf");
			} catch (Exception e) {
				System.err.println("JFR metrics extraction failed: " + e.getMessage());
			} finally {
				try {
					rec.close();
				} catch (Exception ignored) {
				}
				activeJfrRecording = null;
			}
		}
	}

	/**
	 * Starts a programmatic JFR recording on the coordinator, injects
	 * {@code -XX:StartFlightRecording} into every forked node JVM via
	 * {@link ClusterHarness#withJfr}, runs the cluster REPL, and on exit aggregates
	 * all four JFR files (coordinator + 3 nodes) before printing the merged metrics
	 * summary.
	 *
	 * <p>
	 * A <em>single</em> shutdown hook owns the full teardown sequence so that
	 * ordering is guaranteed:
	 * <ol>
	 * <li>Stop coordinator's {@link Recording} (flushes its JFR file).</li>
	 * <li>{@link ClusterHarness#stop()} — destroys node processes; their
	 * {@code dumponexit=true} flag writes each node's JFR file.</li>
	 * <li>Brief sleep to let OS flush all files to disk.</li>
	 * <li>Merge-extract from coordinator + node files → print JSON summary.</li>
	 * </ol>
	 */
	private static void startClusterJfr() throws Exception {
		String modelName = Path.of(modelPath).getFileName().toString();
		String modelStem = modelName.contains(".") ? modelName.substring(0, modelName.lastIndexOf('.')) : modelName;
		String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"));
		String coordinatorJfrName = "juno-" + modelStem + "-" + timestamp + ".jfr";
		Path coordinatorJfrFile = Path.of(coordinatorJfrName);

		// ── Coordinator recording ─────────────────────────────────────────────
		Duration duration = parseJfrDuration(jfrDuration);
		// Same settings file as every other recording — see startProgrammaticJfr().
		warnIfJfrSettingsUnresolved();
		Recording rec = new Recording(JunoJfrSettings.configuration());
		rec.setDuration(duration);
		rec.setDestination(coordinatorJfrFile);
		rec.start();

		print(Color.YELLOW + "  ⏱ JFR recording started — duration=" + jfrDuration + "  output=" + coordinatorJfrName
				+ "  settings=" + JunoJfrSettings.describe() + Color.RESET + "\n");

		// ── Cluster setup — nodes get their own JFR via withJfr() ─────────────
		String modeLabel = pType == ParallelismType.TENSOR ? "tensor-parallel" : "pipeline-parallel";
		print(Color.CYAN_BOLD + "▶ Starting 3-node " + modeLabel + " cluster (forked JVMs)..." + Color.RESET);
		if (TensorParallelNotice.applies(pType))
			System.out.println("  " + Color.YELLOW + "WARNING: " + TensorParallelNotice.TEXT + Color.RESET);

		int totalLayers, numHeads, vocabSize;
		try (GgufReader cfgReader = GgufReader.open(Path.of(modelPath))) {
			LlamaConfig cfg2 = LlamaConfig.from(cfgReader);
			totalLayers = cfg2.numLayers();
			numHeads = cfg2.numHeads();
			vocabSize = cfg2.vocabSize();
		}

		ClusterHarness harness = ((pType == ParallelismType.TENSOR)
				? ClusterHarness.tensorNodes(modelPath, totalLayers, numHeads)
				: ClusterHarness.threeNodes(modelPath, totalLayers)).withJfr(jfrDuration, timestamp);

		applyLora(harness);
		if (healthMode) {
			harness.withHealthUrl("http://localhost:" + healthPort);
		}

		// ── Single combined shutdown hook — ordering matters ──────────────────
		final Recording recRef = rec;
		final String modelStemFinal = modelStem;
		final String modelNameFinal = modelName;
		final ClusterHarness harnessRef = harness;
		final Path coordFile = coordinatorJfrFile;
		Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(() -> {
			// 1. Stop coordinator recording so its JFR file is fully written.
			try {
				if (recRef.getState() == RecordingState.RUNNING)
					recRef.stop();
			} catch (Exception ignored) {
			}

			// 2. Stop cluster → destroys node processes → dumponexit fires on each node.
			print("\n" + Color.YELLOW + "⏹ Shutting down cluster..." + Color.RESET);
			try {
				harnessRef.stop();
			} catch (Exception ignored) {
			}
			print(Color.YELLOW + "- Cluster stopped." + Color.RESET);

			// 3. Wait for coordinator + node JFR files to be fully flushed to disk.
			try {
				Thread.sleep(2000);
			} catch (InterruptedException ignored) {
			}

			// 4. Merge-extract from coordinator + all node files and print.
			try {
				recRef.close();
				List<Path> allFiles = new ArrayList<>();
				allFiles.add(coordFile);
				allFiles.addAll(harnessRef.nodeJfrFiles());
				extractAndPrintJfrMetricsMerged(allFiles, modelStemFinal, modelNameFinal);
			} catch (Exception e) {
				System.err.println("JFR metrics extraction failed: " + e.getMessage());
			}
		}));

		harness.start();
		print(Color.GREEN + "- Cluster ready  (" + modeLabel + "  " + dtype + " activations)" + Color.RESET + "\n");

		var pipeline = (pType == ParallelismType.TENSOR)
				? harness.pipeline()
				: new ProcessPipelineClient(harness.nodeAddresses(), vocabSize, dtype);

		Tokenizer tokenizer;
		try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
			tokenizer = GgufTokenizer.load(reader);
		}

		var kvCache = new KVCacheManager(new GpuKVCache(512L * 1024 * 1024), new CpuKVCache(4096));
		var loop = new GenerationLoop(tokenizer, Sampler.create(), pipeline, kvCache, prefillMode,
				PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.CLUSTER_REPL, prefillBatch, true, null),
				cab.ml.juno.coordinator.SpeculativeDecodeOptions.resolve(specType, specNgramN, specNgramM));
		printSharedPrefixPolicy(loop);

		startRepl(loop, tokenizer); // calls System.exit(0) on quit — shutdown hook fires from there
	}

	/**
	 * Merges the given JFR files (coordinator + node files), extracts metrics, and
	 * prints the JSON summary to the console — same presentation as
	 * {@link #extractAndPrintJfrMetrics} but across multiple files.
	 *
	 * <p>
	 * Files that do not exist (e.g. a node that crashed before dumping) are
	 * silently skipped so a partial result is still reported.
	 */
	private static void extractAndPrintJfrMetricsMerged(List<Path> jfrFiles, String modelStem, String modelFilename) {
		try {
			List<Path> existing = jfrFiles.stream().filter(java.nio.file.Files::exists).toList();
			print("\n" + Color.CYAN_BOLD + "  ┌─────────────────────────────────────────────────┐");
			print("  │              JFR Metrics Summary                │");
			print("  └─────────────────────────────────────────────────┘" + Color.RESET);
			print(Color.GREEN + "  - Metrics written → target/metrics/metrics.json" + Color.RESET);
			for (Path f : existing) {
				print(Color.DIM + "  JFR file         → " + f.toAbsolutePath() + Color.RESET);
				String json = MetricsMain.extractToJson(f, modelStem, modelFilename);
				print(Color.DIM + json + Color.RESET);
			}
			print("");
		} catch (Exception e) {
			print(Color.RED + "  - Could not extract JFR metrics: " + e.getMessage() + Color.RESET);
		}
	}

	private static Duration parseJfrDuration(String s) {
		if (s == null || s.isBlank())
			return Duration.ofMinutes(5);
		s = s.trim().toLowerCase();
		if (s.endsWith("h"))
			return Duration.ofHours(Long.parseLong(s.substring(0, s.length() - 1)));
		if (s.endsWith("m"))
			return Duration.ofMinutes(Long.parseLong(s.substring(0, s.length() - 1)));
		if (s.endsWith("s"))
			return Duration.ofSeconds(Long.parseLong(s.substring(0, s.length() - 1)));
		return Duration.ofSeconds(Long.parseLong(s));
	}

	/**
	 * Calls {@link MetricsMain#extractToJson} on the finished JFR file, then prints
	 * the resulting JSON to the REPL console inside a highlighted box.
	 */
	private static void extractAndPrintJfrMetrics(Path jfrFile, String modelStem, String modelFilename) {
		try {
			print("\n" + Color.CYAN_BOLD + "  ┌─────────────────────────────────────────────────┐");
			print("  │              JFR Metrics Summary                │");
			print("  └─────────────────────────────────────────────────┘" + Color.RESET);
			String json = MetricsMain.extractToJson(jfrFile, modelStem, modelFilename);
			print(Color.DIM + json + Color.RESET);
			print(Color.GREEN + "  - Metrics written → target/metrics/metrics.json" + Color.RESET);
			print(Color.DIM + "  JFR file         → " + jfrFile.toAbsolutePath() + Color.RESET + "\n");
		} catch (Exception e) {
			print(Color.RED + "  - Could not extract JFR metrics: " + e.getMessage() + Color.RESET);
		}
	}

	// ── Local mode (unchanged from original) ──────────────────────────────────

	private static void runLocalRepl() throws Exception {
		print(Color.CYAN + "▶ Starting local in-process " + nodeCount + "-node pipeline..." + Color.RESET);

		LlamaConfig config;
		Tokenizer tokenizer;
		try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
			config = LlamaConfig.from(reader);
			tokenizer = GgufTokenizer.load(reader);
		}
		registerEmbeddedChatTemplate(modelPath);

		// Local, in-process pipeline-parallelism simulation — every "node" is a
		// stage in this same JVM with no real VRAM difference between stages, so
		// split layers evenly rather than routing through ShardPlanner's
		// VRAM-aware greedy algorithm (correct for real clusters, but a
		// deliberately huge per-node VRAM figure to keep it from ever rejecting
		// a local run causes it to hand nearly the whole model to node 0 and one
		// layer each to every other node — see ShardMap.evenSplit javadoc).
		ShardMap shardMap = ShardMap.evenSplit("model", config.numLayers(), nodeCount);
		// Load .lora adapters for inference-only playback if --lora-play was given
		LoraAdapterSet playAdapters = null;
		if (loraPlayPath != null) {
			List<cab.ml.juno.lora.LoraPlaySpec.Entry> playEntries = cab.ml.juno.lora.LoraPlaySpec.parse(loraPlayPath);
			print(Color.CYAN + "  - Loading LoRA adapters for inference: " + describePlayEntries(playEntries)
					+ Color.RESET);
			long t0 = System.currentTimeMillis();
			playAdapters = cab.ml.juno.lora.LoraPlaySpec.loadAndMerge(loraPlayPath);
			commitPlaybackEvent(playAdapters, System.currentTimeMillis() - t0);
			print(Color.GREEN + "  - Loaded " + playAdapters.size() + " LoRA adapters from " + playEntries.size()
					+ " file(s)  (inference-only, no training)" + Color.RESET);
		}
		List<ForwardPassHandler> handlers = new ArrayList<>();
		GpuContext gpuCtx = prepareGpuContext();
		// One MatVec per process — shares the same GpuContext / cuBLAS handle across
		// shards.
		MatVec sharedBackend = (gpuCtx != null) ? gpuCtx.createMatVec() : ForwardPassHandlerLoader.selectBackend();
		if (loraPlayback())
			cab.ml.juno.node.LoraTrainNotices.clear();
		// --lora-serve without --lora-play: the playback handlers with no adapter of their own
		LoraAdapterSet loaded = playAdapters == null && loraServe != null ? LoraAdapterSet.none() : playAdapters;
		for (var assignment : shardMap.assignments()) {
			var context = ShardContext.from(assignment, config.vocabSize(), config.hiddenDim(), config.numHeads());
			handlers.add(ForwardPassHandlerLoader.load(Path.of(modelPath), context, sharedBackend, loaded));
		}
		if (loraServe != null)
			serveAdapters(handlers, playAdapters);
		if (loraPlayback()) {
			if (cab.ml.juno.node.LoraMmqPolicy.enabledForPlayback(sharedBackend))
				print(Color.GREEN + "  - " + MmqOptions.ENABLED_NOTICE + " (LoRA playback)" + Color.RESET);
			for (String notice : cab.ml.juno.node.LoraTrainNotices.drain())
				print(Color.YELLOW + "  - " + notice + Color.RESET);
		}

		// MUST run before LocalInferencePipeline.from() below: prepareVisionHandler()
		// replaces handlers.get(0) in place with a VisionAwareForwardPassHandler when
		// the loaded model is vision-capable. LocalInferencePipeline.from() captures a
		// direct reference to each handler into its NodeStage list at construction
		// time — if the wrap happens after that call, the pipeline keeps using the
		// unwrapped text handler forever and vision requests silently never reach the
		// vision-aware code path (see CHANGELOG "vision handler wiring order").
		LlavaHandlerFactory.Built visionBuilt = prepareVisionHandler(modelPath, mmprojPath, handlers, config);

		var pipeline = LocalInferencePipeline.from(shardMap, new ArrayList<>(handlers), config.vocabSize(),
				config.hiddenDim(), config.numHeads());

		cab.ml.juno.coordinator.SpeculativeDecodeOptions specOptions = cab.ml.juno.coordinator.SpeculativeDecodeOptions
				.resolve(specType, specNgramN, specNgramM, modelDraftPath);
		InferencePipeline draftPipeline = null;
		if (specOptions.specType() == cab.ml.juno.coordinator.SpeculativeDecodeOptions.SpecType.DRAFT_SIMPLE) {
			print(Color.CYAN + "  - Loading draft model: " + specOptions.modelDraftPath() + Color.RESET);
			long tDraft = System.currentTimeMillis();
			try {
				draftPipeline = loadDraftPipeline(specOptions.modelDraftPath(), sharedBackend);
			} catch (OutOfMemoryError e) {
				System.err.println("ERROR: --model-draft failed to load (out of memory): "
						+ specOptions.modelDraftPath()
						+ " — reduce --gpu-layers, use a smaller draft model, or drop --spec-type draft-simple");
				System.exit(1);
				return;
			}
			print(Color.GREEN + "  - Draft model loaded in " + (System.currentTimeMillis() - tDraft)
					+ "ms  (vocab=" + draftPipeline.vocabSize() + ")" + Color.RESET);
		}

		var kvCache = new KVCacheManager(new GpuKVCache(512L * 1024 * 1024), new CpuKVCache(4096));
		boolean staticSchedule = cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv()
				.mode() == cab.ml.juno.kvcache.ServeScheduleOptions.Mode.STATIC;
		int resolvedPrefillBatch = PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.LOCAL_REPL, prefillBatch,
				staticSchedule, gpuCtx, handlers);
		if (prefillBatch == null && staticSchedule && gpuCtx != null)
			log.info("Prefill chunk size resolved to " + resolvedPrefillBatch
					+ " (adaptive, free VRAM=" + (gpuCtx.freeVramBytes() / (1024 * 1024)) + " MiB)");
		var loop = new GenerationLoop(tokenizer, Sampler.create(), pipeline, kvCache, prefillMode,
				resolvedPrefillBatch, specOptions, draftPipeline);
		printSharedPrefixPolicy(loop);
		var scheduler = new cab.ml.juno.coordinator.RequestScheduler(1000, loop, resolveBatchConfig(),
				cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv());
		if (apiPort > 0) {
			ModelRegistry registry = buildLocalModelRegistry(config, modelPath);
			var apiServer = new cab.ml.juno.coordinator.InferenceApiServer(scheduler, registry, byteOrder, cliGrammar,
					embeddingsEnabled, PoolingMode.parse(pooling));
			apiServer.setSamplingFieldOptions(samplingFieldOptions());
			registerVisionRoutes(apiServer, scheduler, registry, visionBuilt);
			configureSessionStore(apiServer, scheduler);
			cab.ml.juno.player.models.ModelStoreRoutes.attach(apiServer);
			apiServer.start(apiPort);
			print(Color.GREEN + "  - Local API server on http://localhost:" + apiPort
					+ " (OpenAI: /v1/chat/completions)" + Color.RESET);
			if (embeddingsEnabled)
				print(Color.GREEN + "  - Embeddings enabled: POST /v1/embeddings  (pooling="
						+ PoolingMode.parse(pooling) + ")" + Color.RESET);
			Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(apiServer::stop));
		}

		// ── Health reporters for in-process nodes ─────────────────────────────
		if (healthMode) {
			String base = "http://localhost:" + healthPort;
			List<HealthReporter> reporters = new ArrayList<>();
			for (var assignment : shardMap.assignments()) {
				HealthReporter r = new HealthReporter(assignment.nodeId(), base);
				r.startBackground();
				reporters.add(r);
			}
			activeReporters.addAll(reporters);
			Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(() -> {
				for (HealthReporter r : reporters)
					r.stop();
			}));
		}

		startRepl(loop, tokenizer);
	}

	/**
	 * Loads a second, independent single-node text pipeline for {@code
	 * --spec-type draft-simple} ({@code --model-draft}). Always a single shard
	 * (draft models are small — no need to pipeline-parallel them) and never
	 * carries LoRA adapters or vision wrapping; shares the target's {@link MatVec}
	 * backend (same {@link GpuContext}/cuBLAS handle, following the same {@code
	 * --gpu-layers} device policy) rather than opening a second GPU context.
	 */
	private static InferencePipeline loadDraftPipeline(String draftModelPath, MatVec sharedBackend)
			throws Exception {
		LlamaConfig draftConfig;
		try (GgufReader reader = GgufReader.open(Path.of(draftModelPath))) {
			draftConfig = LlamaConfig.from(reader);
		}
		ShardMap draftShardMap = ShardMap.evenSplit("draft-model", draftConfig.numLayers(), 1);
		var draftContext = ShardContext.from(draftShardMap.assignments().get(0), draftConfig.vocabSize(),
				draftConfig.hiddenDim(), draftConfig.numHeads());
		ForwardPassHandler draftHandler = ForwardPassHandlerLoader.load(Path.of(draftModelPath), draftContext,
				sharedBackend, null);
		return LocalInferencePipeline.from(draftShardMap, List.of(draftHandler), draftConfig.vocabSize(),
				draftConfig.hiddenDim(), draftConfig.numHeads());
	}

	/**
	 * Detects a vision-capable model and, if found, wraps {@code handlers.get(0)}
	 * in place with a {@link VisionAwareForwardPassHandler}.
	 *
	 * <p><b>Call this BEFORE {@link LocalInferencePipeline#from}.</b>
	 * {@code LocalInferencePipeline.from()} reads {@code handlers.get(i)} once,
	 * at construction time, and stores that exact reference in each
	 * {@code NodeStage} — it never re-reads the list afterwards. Mutating
	 * {@code handlers} after the pipeline is built has no effect on the
	 * already-constructed pipeline, which then keeps calling the unwrapped text
	 * handler for the lifetime of the process; vision requests never reach
	 * {@link VisionAwareForwardPassHandler}, and image patches registered by
	 * {@code VisionChatHandler} are silently never looked up.
	 *
	 * @return the wired vision components, or {@code null} if the loaded model
	 *         is not vision-capable (nothing was wrapped)
	 */
	private static LlavaHandlerFactory.Built prepareVisionHandler(String modelPath, String mmprojPath,
			List<ForwardPassHandler> handlers, LlamaConfig config) {
		// Build/version marker — fires in under a second, long before the prefill
		// that follows. If this string doesn't match what you expect from the
		// latest delivered files, the running jar is STALE — stop here and
		// rebuild rather than spending 20-30 minutes on a prefill whose result
		// you won't be able to trust. Added 2026-07-20 after two separate stale
		// -build incidents this session (StubForwardPassHandler missing a
		// constructor; the text-embedding-stats log line never appearing) each
		// cost a full ~25-minute cycle to even notice.
		log.info("[vision] BUILD MARKER: session42-2026-07-20 "
				+ "(includes: quick_gelu dispatch, EXIF orientation correction, "
				+ "unconditional forwardBatch/forward entry logging, per-window text-embedding-stats aggregate)");
		log.info("[vision] prepareVisionHandler — modelPath=" + modelPath + "  mmprojPath=" + mmprojPath
				+ "  handlers=" + (handlers == null ? "null" : handlers.size()));
		try {
			Path mmproj = mmprojPath != null ? Path.of(mmprojPath) : null;
			boolean isVision = LlavaHandlerFactory.isVisionArchitecture(Path.of(modelPath), mmproj);
			log.info("[vision] isVisionArchitecture=" + isVision);
			if (!isVision) {
				log.info("[vision] Not a vision model — skipping handler wrap"
						+ (mmproj == null ? " (no --mmproj-path given; pass one if this is a known I2T model)" : ""));
				return null;
			}
			log.info("[vision] Building vision handler from " + handlers.size() + " loaded handler(s)");
			LlavaHandlerFactory.Built built = LlavaHandlerFactory.buildFromHandlers(Path.of(modelPath), mmproj,
					handlers, config);
			log.info("[vision] Built — encoder patches=" + built.config().numPatches() + "  outputDim="
					+ built.encoder().outputDim() + "  imageTokenId=" + built.imageTokenId()
					+ "  handlers.get(0) now=" + handlers.get(0).getClass().getName());
			return built;
		} catch (Exception e) {
			log.severe("[vision] prepareVisionHandler FAILED: " + e.getClass().getName() + ": " + e.getMessage());
			java.util.Arrays.stream(e.getStackTrace()).limit(8).forEach(f -> log.severe("[vision]   at " + f));
			return null;
		}
	}

	/**
	 * Registers {@code POST /v1/vision/chat} and {@code /v1/vision/chat/stream}
	 * on {@code apiServer} when {@code built} is non-null. Call this AFTER
	 * {@code apiServer} exists; the handler wrap itself must already have
	 * happened via {@link #prepareVisionHandler}, before the pipeline was built.
	 */
	/**
	 * Session save and restore routes over the {@code --session-dir} directory, if one is set; without it they answer
	 * 400 naming the flag. A cluster's nodes write their own layers under the same path on their hosts.
	 */
	/** Whether this process plays LoRA adapters on the playback handlers: {@code --lora-play} or {@code --lora-serve}. */
	static boolean loraPlayback() {
		return loraPlayPath != null || loraServe != null;
	}

	/**
	 * Hands the {@code --lora-serve} adapters to every handler and publishes their names for request validation.
	 *
	 * @param overlay the {@code --lora-play} set applied to every request, or null
	 */
	private static void serveAdapters(List<ForwardPassHandler> handlers, LoraAdapterSet overlay) throws IOException {
		cab.ml.juno.lora.LoraAdapterCatalog catalog = cab.ml.juno.lora.LoraAdapterCatalog.load(overlay, loraServe);
		for (ForwardPassHandler h : handlers) {
			if (!(h instanceof cab.ml.juno.node.LoraServingHandler s))
				throw new IllegalStateException("--lora-serve: the handler for this model cannot play adapters per request ("
						+ h.getClass().getSimpleName() + ")");
			s.serveAdapters(catalog);
		}
		cab.ml.juno.node.LoraRequestSelections.shared().serve(catalog.names());
		print(Color.GREEN + "  - Serving LoRA adapters per request (x_juno_loras): " + catalog.names()
				+ (overlay != null ? "; --lora-play adapters apply to every request" : "") + Color.RESET);
	}

	private static void configureSessionStore(cab.ml.juno.coordinator.InferenceApiServer apiServer,
			cab.ml.juno.coordinator.RequestScheduler scheduler) throws java.io.IOException {
		var store = cab.ml.juno.coordinator.SessionStore.configure(scheduler, java.nio.file.Path.of(modelPath),
				loraPlayPath);
		apiServer.setSessionStore(store);
		store.directory().ifPresent(d -> print(Color.GREEN + "  Session saves and restores under " + d
				+ " (POST /v1/sessions/{id}/save, /restore)" + Color.RESET));
	}

	private static void registerVisionRoutes(cab.ml.juno.coordinator.InferenceApiServer apiServer,
			cab.ml.juno.coordinator.RequestScheduler scheduler, ModelRegistry registry,
			LlavaHandlerFactory.Built built) {
		if (built == null) {
			return;
		}
		VisionChatHandler visionChatHandler = new VisionChatHandler(scheduler, registry, built.encoder(),
				built.visionHandler(), samplingFieldOptions());
		apiServer.addRoutes(app -> {
			app.post("/v1/vision/chat", visionChatHandler::handleBlocking);
			app.post("/v1/vision/chat/stream", visionChatHandler::handleStreaming);
			log.info("[vision] Routes registered: POST /v1/vision/chat  POST /v1/vision/chat/stream");
		});
		print(Color.GREEN + "  - Vision routes registered (POST /v1/vision/chat)" + Color.RESET);
	}

	/**
	 * Resolves the GGUF-embedded {@code tokenizer.chat_template} (if any) for
	 * {@code modelPath} and registers it in {@link EmbeddedChatTemplateRegistry}
	 * under every model-id key a downstream text-inference call site might use
	 * for this process's requests: the short {@link ChatModelType} key (REPL
	 * sessions — see {@link #startRepl}) and the raw GGUF filename (REST API
	 * model ids — see {@link #buildLocalModelRegistry} and
	 * {@code cab.ml.juno.registry.ModelIdResolver}). Either key reaching
	 * {@code ChatTemplateFormatter.forModelType} then picks
	 * up the same resolved template.
	 *
	 * <p>Base text-inference surface only (local REPL, cluster REPL, and their
	 * REST/OpenAI API servers) — deliberately
	 * <b>not</b> called from {@link #runLoraRepl}: LoRA train and
	 * {@code --lora-play} keep using the named template so train-time and
	 * inference-time formatting stay identical for adapter recall (see
	 * {@link EmbeddedChatTemplateRegistry}). A failure here (unreadable file,
	 * unusable template) falls back silently — chat-template resolution never
	 * blocks model load.
	 */
	private static void registerEmbeddedChatTemplate(String modelPath) {
		String chatKey = ChatModelType.fromPath(modelPath);
		String filenameKey = Path.of(modelPath).getFileName().toString();
		try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
			boolean present = GgufChatTemplateResolver.hasEmbeddedTemplate(reader);
			if (present) {
				ChatTemplate resolved = GgufChatTemplateResolver.resolve(reader, chatKey);
				EmbeddedChatTemplateRegistry.register(chatKey, resolved);
				EmbeddedChatTemplateRegistry.register(filenameKey, resolved);
				print(Color.DIM + (GgufChatTemplateResolver.rendersEmbedded(resolved)
						? "  GGUF embedded chat template: detected, validated, and in use (named fallback: "
								+ resolved.modelType() + ")"
						: "  GGUF embedded chat template: detected, but it uses syntax Juno does not render; using the named "
								+ "template '" + resolved.modelType() + "'")
						+ Color.RESET);
			}
		} catch (Exception e) {
			log.fine(() -> "Chat-template resolution skipped for " + modelPath + ": " + e.getMessage());
		}
	}

	private static ModelRegistry buildLocalModelRegistry(LlamaConfig config, String modelPath) {
		ModelRegistry registry = new ModelRegistry(ShardPlanner.create());
		long vramPerLayer = 4L * config.hiddenDim() * config.hiddenDim() * 2;
		String filename = Path.of(modelPath).getFileName().toString();
		QuantizationType quant = LlamaConfig.fromFilename(filename);
		ModelDescriptor descriptor = new ModelDescriptor(filename, config.architecture(), config.numLayers(),
				config.hiddenDim(), config.vocabSize(), config.numHeads(), vramPerLayer, quant, modelPath,
				ModelStatus.LOADED, Instant.now());
		registry.putLoaded(descriptor);
		return registry;
	}

	private static BatchConfig resolveBatchConfig() {
		BatchConfig batch = ServeBatchOptions.resolve(parallel, batchWindowMs).toBatchConfig();
		if (cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv().mode()
				== cab.ml.juno.kvcache.ServeScheduleOptions.Mode.CONTINUOUS)
			batch = cab.ml.juno.coordinator.ServeSchedulePolicy.runningSetConfig(batch);
		// --spec-type only wires into GenerationLoop.generate() (single-request path);
		// GenerationLoop.generateBatch() (static multi-request batching, entries.size() > 1)
		// does not draft/verify yet — a request that lands in a concurrent batch decodes
		// without speculation, silently, unless flagged here.
		if (batch.isBatchingEnabled() && cab.ml.juno.coordinator.SpeculativeDecodeOptions
				.resolve(specType, specNgramN, specNgramM, modelDraftPath).enabled()) {
			System.out.println(String.format(
					"  %sWARNING: --spec-type only speculates for requests decoded one at a time; "
							+ "under concurrent load --parallel %d's static batching decodes without "
							+ "speculation for any request sharing a batch (no silent throughput loss — "
							+ "just no speculative gain there)%s%n",
					Color.YELLOW, batch.maxBatchSize(), Color.RESET));
		}
		if (LoraPlaybackBatchNotice.applies(loraPlayback(), batch.isBatchingEnabled()))
			System.out.println("  " + Color.YELLOW + "WARNING: " + LoraPlaybackBatchNotice.TEXT + Color.RESET);
		return batch;
	}

	private static GpuContext prepareGpuContext() {
		boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
		if (!useGpu || !gpuAvailable)
			return null;
		int dev = Math.max(0, Integer.getInteger("juno.cuda.device", 0));
		int devCount = CudaAvailability.isAvailable() ? CudaAvailability.deviceCount() : RocmAvailability.deviceCount();
		if (dev >= devCount) {
			log.warning("juno.cuda.device=" + dev + " out of range — using CPU matmul for local REPL");
			return null;
		}
		final GpuContext gpuCtx = GpuContext.shared(dev);
		Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(gpuCtx::close));
		return gpuCtx;
	}
	// ── Cluster mode (unchanged from original) ─────────────────────────────────

	/**
	 * Hands {@code --lora-play} and {@code --lora-serve} to the forked nodes, on every cluster path, and publishes
	 * the served names for the coordinator's request validation.
	 */
	private static void applyLora(ClusterHarness harness) {
		if (loraServe != null) {
			harness.withLoraServe(loraServe);
			// the coordinator validates x_juno_loras by name; the nodes load the files
			cab.ml.juno.node.LoraRequestSelections.shared().serve(cab.ml.juno.lora.LoraServeSpec.parse(loraServe)
					.stream().map(cab.ml.juno.lora.LoraServeSpec.Entry::name).toList());
			print(Color.CYAN + "  - LoRA adapters served per request (x_juno_loras) on every node: " + loraServe
					+ Color.RESET);
		}
		if (loraPlayPath != null && !loraPlayPath.isBlank()) {
			harness.withLoraPlay(loraPlayPath);
			print(Color.CYAN + "  - LoRA inference overlay will be applied on every node: " + loraPlayPath
					+ Color.RESET);
		}
	}

	private static void runClusterRepl() throws Exception {
		String modeLabel = pType == ParallelismType.TENSOR ? "tensor-parallel" : "pipeline-parallel";
		print(Color.CYAN_BOLD + "▶ Starting 3-node " + modeLabel + " cluster (forked JVMs)..." + Color.RESET);
		if (TensorParallelNotice.applies(pType))
			System.out.println("  " + Color.YELLOW + "WARNING: " + TensorParallelNotice.TEXT + Color.RESET);

		LlamaConfig config;
		try (GgufReader cfgReader = GgufReader.open(Path.of(modelPath))) {
			config = LlamaConfig.from(cfgReader);
		}
		registerEmbeddedChatTemplate(modelPath);

		ClusterHarness harness = (pType == ParallelismType.TENSOR)
				? ClusterHarness.tensorNodes(modelPath, config.numLayers(), config.numHeads())
				: ClusterHarness.threeNodes(modelPath, config.numLayers());
		applyLora(harness);

		if (healthMode) {
			harness.withHealthUrl("http://localhost:" + healthPort);
		}

		Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(() -> {
			print("\n" + Color.YELLOW + "⏹ Shutting down cluster..." + Color.RESET);
			try {
				harness.stop();
			} catch (Exception e) {
				/* best effort */ }
			print(Color.YELLOW + "- Cluster stopped." + Color.RESET);
		}));

		harness.start();
		print(Color.GREEN + "- Cluster ready  (" + modeLabel + "  " + dtype + " activations)" + Color.RESET + "\n");

		var pipeline = (pType == ParallelismType.TENSOR) ? harness.pipeline()
				: new ProcessPipelineClient(harness.nodeAddresses(), config.vocabSize(), dtype);

		Tokenizer tokenizer;
		try (GgufReader reader = GgufReader.open(Path.of(modelPath))) {
			tokenizer = GgufTokenizer.load(reader);
		}

		var kvCache = new KVCacheManager(new GpuKVCache(512L * 1024 * 1024), new CpuKVCache(4096));
		var loop = new GenerationLoop(tokenizer, Sampler.create(), pipeline, kvCache, prefillMode,
				PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.CLUSTER_REPL, prefillBatch, true, null),
				cab.ml.juno.coordinator.SpeculativeDecodeOptions.resolve(specType, specNgramN, specNgramM));
		printSharedPrefixPolicy(loop);
		BatchConfig clusterBatch = resolveBatchConfig();
		if (clusterBatch.isBatchingEnabled())
			System.out.println("  " + Color.YELLOW + "WARNING: " + cab.ml.juno.coordinator.ClusterBatchNotice.TEXT
					+ Color.RESET);
		var scheduler = new cab.ml.juno.coordinator.RequestScheduler(1000, loop, clusterBatch,
				cab.ml.juno.kvcache.ServeScheduleOptions.fromEnv());
		if (apiPort > 0) {
			ModelRegistry registry = buildLocalModelRegistry(config, modelPath);
			var apiServer = new cab.ml.juno.coordinator.InferenceApiServer(scheduler, registry, byteOrder, cliGrammar,
					embeddingsEnabled, PoolingMode.parse(pooling));
			apiServer.setSamplingFieldOptions(samplingFieldOptions());
			configureSessionStore(apiServer, scheduler);
			cab.ml.juno.player.models.ModelStoreRoutes.attach(apiServer);
			apiServer.start(apiPort);
			print(Color.GREEN + "  - Cluster API server on http://localhost:" + apiPort
					+ " (OpenAI: /v1/chat/completions)" + Color.RESET);
			if (embeddingsEnabled)
				print(Color.YELLOW
						+ "  - --embeddings requested but /v1/embeddings is local/single-shard only; "
						+ "cluster mode fails closed (HTTP 400) on every embeddings request" + Color.RESET);
			Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(apiServer::stop));
		}

		startRepl(loop, tokenizer);
	}

	// ── Standard REPL loop ────────────────────────────────────────────────────

	private static void startRepl(GenerationLoop loop, Tokenizer tokenizer) throws IOException {
		SamplingParams params = samplingParamsFromCli();

		ChatHistory history = new ChatHistory();
		print("");
		print(Color.DIM + "Type your prompt and press Enter. Type 'exit' or Ctrl-C to quit." + Color.RESET);
		print("");

		BufferedReader stdin = new BufferedReader(new InputStreamReader(System.in));
		String line;

		while (true) {
			System.out.print(Color.CYAN_BOLD + "you> " + Color.RESET);
			System.out.flush();

			line = stdin.readLine();
			if (line == null)
				break;
			line = line.strip();
			if (line.isEmpty())
				continue;
			if (line.equalsIgnoreCase("exit") || line.equalsIgnoreCase("quit"))
				break;

			history.addUser(line);
			String modelType = ChatModelType.fromPath(modelPath);
			InferenceRequest request = InferenceRequest.ofSession(history.sessionId(), modelType, history.getMessages(),
					params, RequestPriority.NORMAL);

			System.out.print(Color.GREEN_BOLD + "bot> " + Color.RESET);
			System.out.flush();

			long start = System.currentTimeMillis();
			var consumer = streamingConsumer(verbose);
			GenerationResult result = loop.generate(request, consumer);
			history.addAssistant(result.text());

			long elapsed = System.currentTimeMillis() - start;
			System.out.println();
			System.out.printf(Color.GREEN + "     Generated [%d tokens · %d ms · %s]" + Color.RESET + "%n",
					result.generatedTokens(), elapsed, dtype);
			System.out.println();
			activeReporters.forEach(r -> r.recordLatency(elapsed));
		}

		loop.evictSession(history.sessionId());
		print(Color.YELLOW + "\nbye." + Color.RESET);
		stopAndExtractActiveJfr();
		System.exit(0);
	}

	// ── Helpers ───────────────────────────────────────────────────────────────

	private static TokenConsumer streamingConsumer(boolean verbose) {
		return new TokenConsumer() {
			@Override
			public void onToken(String piece, int tokenId, int step) {
				if (!verbose)
					System.out.print(piece);
				else
					System.out.println("[" + step + ":" + tokenId + "]" + piece);
				System.out.flush();
			}

			/** The reply's reasoning (between <think> and </think>), dimmed so the answer stands apart from it. */
			@Override
			public void onReasoning(String piece, int tokenId, int step) {
				if (!verbose)
					System.out.print(Color.DIM + piece + Color.RESET);
				else
					System.out.println("[" + step + ":" + tokenId + " reasoning]" + piece);
				System.out.flush();
			}

			@Override
			public void onPrefillStart(int promptLen) {
				System.out.print(Color.DIM + "(prefilling " + promptLen + " tokens…) " + Color.RESET);
				System.out.flush();
			}

			@Override
			public void onPrefillComplete() {
				// Clear the whole prefill status line (ANSI \r alone leaves a tail).
				System.out.print("\r\033[2K" + Color.GREEN + "bot> " + Color.RESET);
				System.out.flush();
			}
		};
	}

	private static void banner() {
		System.out.println(String.format("  %sJuno interactive console  ·  model: %s%s%n", Color.YELLOW_BOLD_BRIGHT,
				Path.of(modelPath).getFileName(), Color.RESET));
		System.out.println(Color.RED_BOLD + "░▀▀█" + Color.GREEN_BOLD + "░█░█" + Color.RESET);
		System.out.println(Color.RED + "░░░█" + Color.GREEN + "░█░█" + Color.RESET);
		System.out.println(Color.RED + "░▀▀░" + Color.GREEN + "░▀▀▀" + Color.RESET);
		System.out.println(Color.BLUE_BOLD + "░█▀█" + Color.YELLOW_BOLD + "░█▀█" + Color.RESET);
		System.out.println(Color.BLUE + "░█░█" + Color.YELLOW + "░█░█" + Color.RESET);
		System.out.println(Color.BLUE + "░▀░▀" + Color.YELLOW + "░▀▀▀" + Color.RESET + "\n");

		if (loraMode) {
			System.out.println(String.format(
					"  %s- LoRA mode  ·  rank=%d  α=%.1f  lr=%s  loss-target=%.1f  max-iters=%d  ·  max_tokens=%d  ·  temperature=%.2f  ·  top_k=%d  ·  top_p=%.2f%s%n",
					Color.PURPLE_BOLD, loraRank, loraAlpha, loraLr, loraLossTargetText, loraMaxIters, maxTokens,
					temperature, topK, topP, Color.RESET));
		} else {
			System.out.println(String.format(
					"  %sdtype=%s · byteOrder=%s · max_tokens=%d · temperature=%.2f · top_k=%d · top_p=%.2f · %s nodes=%d%s%n",
					Color.GREEN_BOLD_BRIGHT, dtype, byteOrder, maxTokens, temperature, topK, topP,
					localMode ? "local" : "cluster", nodeCount, Color.RESET));
		}
		if (jfrDuration != null) {
			System.out.println(
					String.format("  %s⏱ JFR active · duration=%s%s%n", Color.YELLOW, jfrDuration, Color.RESET));
		}
		print("");
		print(Color.YELLOW_BOLD + AiDisclosure.DISCLOSURE_TEXT + Color.RESET);
		print("");
	}

	private static void print(String msg) {
		System.out.println(msg);
		System.out.flush();
	}

	private static ActivationDtype parseDtype(String s) {
		if (s == null)
			return ActivationDtype.FLOAT16;
		return switch (s.toUpperCase()) {
		case "FLOAT32", "F32", "FP32" -> ActivationDtype.FLOAT32;
		case "FLOAT16", "F16", "FP16" -> ActivationDtype.FLOAT16;
		case "INT8", "I8" -> ActivationDtype.INT8;
		default -> {
			System.err.println("WARNING: Unrecognized --dtype '" + s
					+ "' (expected FLOAT32|FLOAT16|INT8) — falling back to FLOAT32");
			yield ActivationDtype.FLOAT32;
		}
		};
	}

	private static cab.ml.juno.coordinator.PrefillMode parsePrefillMode(String s) {
		try {
			return cab.ml.juno.coordinator.PrefillMode.parse(s);
		} catch (IllegalArgumentException e) {
			System.err.println("WARNING: " + e.getMessage() + " — defaulting to 'batched'");
			return cab.ml.juno.coordinator.PrefillMode.BATCHED;
		}
	}

	private static ParallelismType parseParallelismType(String s) {
		if (s == null)
			return ParallelismType.PIPELINE;
		return switch (s.toLowerCase()) {
		case "tensor" -> ParallelismType.TENSOR;
		default -> ParallelismType.PIPELINE;
		};
	}

	private static int parseInt(String s, int def) {
		try {
			return Integer.parseInt(s);
		} catch (NumberFormatException e) {
			return def;
		}
	}

	private static float parseFloat(String s, float def) {
		try {
			return Float.parseFloat(s);
		} catch (NumberFormatException e) {
			return def;
		}
	}

	private static double parseDouble(String s, double def) {
		try {
			return Double.parseDouble(s);
		} catch (NumberFormatException e) {
			return def;
		}
	}
}