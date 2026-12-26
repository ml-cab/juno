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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

import cab.ml.juno.metrics.JunoJfrSettings;
import cab.ml.juno.node.EmbeddedNodeServer;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.NodeBindAddress;
import cab.ml.juno.node.NodeMain;
import cab.ml.juno.node.ParentPipeWatch;
import cab.ml.juno.registry.ParallelismType;

/**
 * Manages the lifecycle of N forked node JVM processes for integration testing.
 *
 * Two parallelism strategies are supported, selected at construction time:
 *
 * PIPELINE (default — threeNodes() factories): 3 nodes, each holding a
 * contiguous layer block. Activations flow node-1 → node-2 → node-3 in serial
 * order. Backed by ProcessPipelineClient.
 *
 * TENSOR (tensorNodes() factories): 3 nodes, each holding ALL layers but a
 * different weight-tensor slice. Every decode step fans out to all nodes in
 * parallel; results are summed (star AllReduce) by the coordinator. Backed by
 * TensorParallelPipelineClient.
 *
 * Usage (pipeline mode): ClusterHarness harness = ClusterHarness.threeNodes();
 * harness.start(); InferencePipeline pipeline = harness.pipeline();
 *
 * Usage (tensor parallel mode): ClusterHarness harness =
 * ClusterHarness.tensorNodes(); harness.start(); InferencePipeline pipeline =
 * harness.pipeline();
 */
public final class ClusterHarness implements AutoCloseable {

	private static final Logger log = Logger.getLogger(ClusterHarness.class.getName());

	private static final long NODE_STARTUP_TIMEOUT_MS = 30_000;

	static final int NODE_1_PORT = 19092;
	static final int NODE_2_PORT = 19093;
	static final int NODE_3_PORT = 19094;
	/** How long a node has to exit through its shutdown hooks once its standard input closes. */
	static final long NODE_STOP_GRACE_MS = 10_000;

	/**
	 * Environment variable naming a folder for what a forked node leaves when it fails: its standard error in
	 * {@code <node id>.log} (with warnings and errors logged there) and its JVM error file. Unset, a node's
	 * standard error is discarded (inherited with {@code JUNO_VERBOSE}) and its error file goes to the working
	 * directory.
	 */
	public static final String NODE_LOG_DIR_ENV = "JUNO_NODE_LOG_DIR";

	private static final int VOCAB_SIZE = EmbeddedNodeServer.VOCAB_SIZE;
	private static final int TOTAL_LAYERS = EmbeddedNodeServer.TOTAL_LAYERS;
	private static final int NUM_HEADS = EmbeddedNodeServer.NUM_HEADS;

	private final List<NodeSpec> specs;
	private final List<Process> processes = new ArrayList<>();
	private final ParallelismType parallelismType;
	// Tensor-parallel model shape — set by tensorNodes() factory, used in
	// startTensorParallel().
	// totalLayers and numHeads come from the factory args; vocabSize is read from
	// GGUF at start().
	private final int configuredTotalLayers;

	private ProcessPipelineClient pipelineClient;
	private TensorParallelPipelineClient tensorPipelineClient;

	private static String modelPath;

	/** Non-null when the caller wants JFR on every node JVM. */
	private String jfrDuration;
	private String jfrTimestamp;
	private String loraPlayPath; // null = no LoRA adapter overlay on forked nodes
	private String loraServe; // null = no per-request adapters on forked nodes (--lora-serve)

	/** Non-null when the caller wants each node JVM to push health probes. */
	private String healthUrl;

	private ClusterHarness(List<NodeSpec> specs) {
		this(specs, null, ParallelismType.PIPELINE, TOTAL_LAYERS, NUM_HEADS);
	}

	private ClusterHarness(List<NodeSpec> specs, String pathToModel, ParallelismType pType) {
		this(specs, pathToModel, pType, TOTAL_LAYERS, NUM_HEADS);
	}

	private ClusterHarness(List<NodeSpec> specs, String pathToModel, ParallelismType pType, int totalLayers,
			int numHeads) {
		this.specs = specs;
		this.parallelismType = pType;
		this.configuredTotalLayers = totalLayers;
		modelPath = pathToModel;
	}

	// ── Pipeline-parallel factories ───────────────────────────────────────────

	public static ClusterHarness threeNodes() {
		return threeNodes(null);
	}

	public static ClusterHarness threeNodes(String modelPath) {
		return threeNodes(modelPath, TOTAL_LAYERS);
	}

	/**
	 * Create a 3-node cluster for a model with {@code totalLayers} transformer
	 * layers. Shard boundaries are computed by dividing layers as evenly as
	 * possible across the three nodes (ceiling-first distribution).
	 *
	 * <pre>
	 *  22 layers -&gt; [0,8)  [8,15)  [15,22)   (TinyLlama-1.1B)
	 *  16 layers -&gt; [0,6)  [6,11)  [11,16)   (Llama-3.2-1B)
	 * </pre>
	 *
	 * @param modelPath   path to a GGUF/llamafile, or null for stub mode
	 * @param totalLayers actual number of transformer layers in the model
	 */
	public static ClusterHarness threeNodes(String modelPath, int totalLayers) {
		if (totalLayers < 3)
			throw new IllegalArgumentException("totalLayers must be >= 3 to split across 3 nodes, got: " + totalLayers);

		int base = totalLayers / 3;
		int extra = totalLayers % 3;
		int end1 = base + (extra > 0 ? 1 : 0);
		int end2 = end1 + base + (extra > 1 ? 1 : 0);

		return new ClusterHarness(
				List.of(new NodeSpec("node-1", "localhost", NODE_1_PORT,
						new ProcessPipelineClient.ShardConfig(0, end1, true, false)),
						new NodeSpec("node-2", "localhost", NODE_2_PORT,
								new ProcessPipelineClient.ShardConfig(end1, end2, false, false)),
						new NodeSpec("node-3", "localhost", NODE_3_PORT,
								new ProcessPipelineClient.ShardConfig(end2, totalLayers, false, true))),
				modelPath, ParallelismType.PIPELINE);
	}

	// ── Tensor-parallel factories (new) ───────────────────────────────────────

	/**
	 * Create a 3-node tensor-parallel cluster (stub mode, no model).
	 *
	 * All 3 nodes receive the full layer range [0, totalLayers) and tensor ranks 0,
	 * 1, 2. NUM_HEADS (32) is even — uneven head distribution across 3 nodes is
	 * fine (10 / 11 / 11); only an odd total head count is rejected.
	 */
	public static ClusterHarness tensorNodes() {
		return tensorNodes(null);
	}

	/**
	 * Create a 3-node tensor-parallel cluster that loads real weights.
	 *
	 * @param modelPath path to a GGUF file, or null for stub mode
	 */
	public static ClusterHarness tensorNodes(String modelPath) {
		return tensorNodes(modelPath, TOTAL_LAYERS, NUM_HEADS);
	}

	/**
	 * Create a 3-node tensor-parallel cluster for a specific model shape.
	 *
	 * Constraint: numHeads must be even (divisible by 2). Uneven distribution
	 * across the 3 nodes is handled by ceiling-division in TensorShardContext. All
	 * 3 nodes receive startLayer=0, endLayer=totalLayers, hasEmbeddings=true,
	 * hasOutputProjection=true. The rank is passed to each node but is not yet used
	 * to slice weights: every node currently loads and runs the full model.
	 *
	 * @param modelPath   path to a GGUF/llamafile, or null for stub mode
	 * @param totalLayers transformer layer count
	 * @param numHeads    attention head count — must be even (divisible by 2)
	 */
	public static ClusterHarness tensorNodes(String modelPath, int totalLayers, int numHeads) {
		if (numHeads % 2 != 0)
			throw new IllegalArgumentException(
					"numHeads (" + numHeads + ") must be even (divisible by 2) " + "for a tensor-parallel cluster");

		return new ClusterHarness(
				List.of(new NodeSpec("node-1", "localhost", NODE_1_PORT,
						new ProcessPipelineClient.ShardConfig(0, totalLayers, true, true)),
						new NodeSpec("node-2", "localhost", NODE_2_PORT,
								new ProcessPipelineClient.ShardConfig(0, totalLayers, true, true)),
						new NodeSpec("node-3", "localhost", NODE_3_PORT,
								new ProcessPipelineClient.ShardConfig(0, totalLayers, true, true))),
				modelPath, ParallelismType.TENSOR, totalLayers, numHeads);
	}

	// ── Lifecycle ─────────────────────────────────────────────────────────────

	/**
	 * Fork all three node JVMs, wait until each reports READY, and load its shard.
	 * If any step fails (a node does not start, or reports that its shard could not
	 * be loaded), the forked JVMs are stopped before the failure is rethrown, so a
	 * failed start never leaves nodes running.
	 */
	public void start() throws IOException, InterruptedException {
		try {
			for (NodeSpec spec : specs) {
				Process proc = launchNode(spec.nodeId(), spec.port());
				processes.add(proc);
				waitForReady(proc, spec.nodeId());
				log.info("Node [" + spec.nodeId() + "] is up on port " + spec.port());
			}

			if (parallelismType == ParallelismType.TENSOR) {
				startTensorParallel();
			} else {
				startPipelineParallel();
			}
		} catch (IOException | InterruptedException | RuntimeException e) {
			try {
				stop();
			} catch (InterruptedException interrupted) {
				Thread.currentThread().interrupt();
				e.addSuppressed(interrupted);
			}
			throw e;
		}
	}

	private void startPipelineParallel() {
		List<ProcessPipelineClient.NodeAddress> addresses = specs.stream()
				.map(s -> new ProcessPipelineClient.NodeAddress(s.host(), s.port())).toList();
		pipelineClient = new ProcessPipelineClient(addresses, VOCAB_SIZE);

		List<ProcessPipelineClient.ShardConfig> shards = specs.stream().map(NodeSpec::pipelineShard).toList();
		pipelineClient.loadShards(shards);

		log.info("Pipeline-parallel cluster ready — 3 nodes, " + TOTAL_LAYERS + " total layers distributed");
	}

	private void startTensorParallel() {
		int worldSize = specs.size();

		// Resolve actual vocabSize from the GGUF file when a real model is being used.
		// The class-level VOCAB_SIZE constant is TinyLlama-specific (32 000) and wrong
		// for other models (e.g. phi-3.5-mini has vocabSize=32 064).
		int vocabSize = VOCAB_SIZE; // fallback for stub mode
		if (modelPath != null) {
			try (GgufReader r = GgufReader.open(java.nio.file.Path.of(modelPath))) {
				vocabSize = LlamaConfig.from(r).vocabSize();
			} catch (java.io.IOException e) {
				log.warning("Could not read vocabSize from GGUF — falling back to " + VOCAB_SIZE + ". Cause: "
						+ e.getMessage());
			}
		}

		List<TensorParallelPipelineClient.NodeAddress> addresses = specs.stream()
				.map(s -> new TensorParallelPipelineClient.NodeAddress(s.host(), s.port())).toList();
		tensorPipelineClient = new TensorParallelPipelineClient(addresses, vocabSize);

		List<TensorParallelPipelineClient.TensorShardConfig> shards = new ArrayList<>();
		for (int rank = 0; rank < worldSize; rank++) {
			shards.add(new TensorParallelPipelineClient.TensorShardConfig(0, configuredTotalLayers, true, // hasEmbeddings
																											// — all
																											// tensor-parallel
																											// nodes
																											// embed
																											// independently
					true, // hasOutputProjection — all nodes produce partial logits
					rank, worldSize));
		}
		tensorPipelineClient.loadShards(shards);

		log.info("Tensor-parallel cluster ready — " + worldSize + " nodes, worldSize=" + worldSize + ", layers="
				+ configuredTotalLayers + ", vocabSize=" + vocabSize);
	}

	// ── Accessors ─────────────────────────────────────────────────────────────

	/**
	 * Returns the InferencePipeline for this cluster, regardless of parallelism
	 * type. Works for both PIPELINE and TENSOR modes. Only valid after start() has
	 * been called.
	 */
	public InferencePipeline pipeline() {
		if (parallelismType == ParallelismType.TENSOR) {
			if (tensorPipelineClient == null)
				throw new IllegalStateException("ClusterHarness not started — call start() first");
			return tensorPipelineClient;
		}
		return pipelineClient();
	}

	/**
	 * Returns the ProcessPipelineClient for PIPELINE mode. Only valid after start()
	 * on a threeNodes() harness. For mode-agnostic code, prefer
	 * {@link #pipeline()}.
	 */
	public ProcessPipelineClient pipelineClient() {
		if (parallelismType == ParallelismType.TENSOR)
			throw new IllegalStateException("pipelineClient() is only valid for PIPELINE mode. Use pipeline().");
		if (pipelineClient == null)
			throw new IllegalStateException("ClusterHarness not started — call start() first");
		return pipelineClient;
	}

	/**
	 * Returns the TensorParallelPipelineClient for TENSOR mode. Only valid after
	 * start() on a tensorNodes() harness.
	 */
	public TensorParallelPipelineClient tensorPipelineClient() {
		if (parallelismType != ParallelismType.TENSOR)
			throw new IllegalStateException("tensorPipelineClient() is only valid for TENSOR mode. Use pipeline().");
		if (tensorPipelineClient == null)
			throw new IllegalStateException("ClusterHarness not started — call start() first");
		return tensorPipelineClient;
	}

	/**
	 * Returns the node addresses in pipeline order. Use this to create additional
	 * ProcessPipelineClient instances.
	 */
	public List<ProcessPipelineClient.NodeAddress> nodeAddresses() {
		return specs.stream().map(s -> new ProcessPipelineClient.NodeAddress(s.host(), s.port())).toList();
	}

	/** Returns the parallelism type this cluster was created with. */
	public ParallelismType parallelismType() {
		return parallelismType;
	}

	/**
	 * Enables JFR on every forked node JVM.
	 *
	 * <p>Must be called before {@link #start()}. Each node is launched with
	 * {@code -XX:StartFlightRecording=duration=<duration>,filename=juno-<nodeId>-<stem>-<timestamp>.jfr,
	 * settings=<juno-metrics.jfc>,dumponexit=true} so its events are written when the process
	 * exits. The settings file is the one {@link JunoJfrSettings} resolves — the same one
	 * the coordinator's own recording uses, so node and coordinator files can be merged
	 * into a single measurement.
	 *
	 * @param duration  human-friendly duration string, e.g. {@code "2m"} or {@code "30s"}
	 * @param timestamp shared timestamp string (yyyyMMdd-HHmmss) — keeps coordinator and node
	 *                  filenames aligned for easy correlation
	 */
	public ClusterHarness withJfr(String duration, String timestamp) {
		this.jfrDuration = duration;
		this.jfrTimestamp = timestamp;
		return this;
	}

	/**
	 * Apply a pre-trained {@code .lora} adapter file at inference on every forked
	 * node JVM. The path is forwarded as {@code -Djuno.lora.play.path=PATH} so
	 * that {@link EmbeddedNodeServer} picks it up when the shard loads. Adapters
	 * are read-only — no optimizer is attached and training is not possible via
	 * this path.
	 *
	 * @param path absolute or relative path to the {@code .lora} checkpoint;
	 *             {@code null} or blank disables the overlay
	 * @return this (fluent)
	 */
	public ClusterHarness withLoraPlay(String path) {
		this.loraPlayPath = path;
		return this;
	}

	/**
	 * Load {@code --lora-serve} adapters ({@code name=path[:scale],...}) on every forked node, to be picked per
	 * request ({@code x_juno_loras}, carried by each forward pass). Forwarded as {@code -Djuno.lora.serve=...}.
	 */
	public ClusterHarness withLoraServe(String spec) {
		this.loraServe = spec;
		return this;
	}

	/**
	 * Instructs each forked node JVM to push periodic health probes to the given
	 * URL base (e.g. {@code "http://localhost:8081"}). The node ID and its JVM
	 * heap stats are used as the payload, populating the health dashboard.
	 *
	 * <p>Must be called before {@link #start()}.
	 *
	 * @param baseUrl base URL of the health sidecar, without trailing slash
	 * @return {@code this} for chaining
	 */
	public ClusterHarness withHealthUrl(String baseUrl) {
		this.healthUrl = baseUrl;
		return this;
	}

	/**
	 * Returns the expected JFR output paths for every node, in node order.
	 * Only meaningful after {@link #withJfr(String, String)} has been called.
	 */
	public List<Path> nodeJfrFiles() {
		if (jfrDuration == null)
			return List.of();
		String stem = modelPath != null ? stemOf(modelPath) : "model";
		return specs.stream()
				.map(s -> Path.of("juno-" + s.nodeId() + "-" + stem + "-" + jfrTimestamp + ".jfr"))
				.toList();
	}

	private static String stemOf(String path) {
		String name = Path.of(path).getFileName().toString();
		int dot = name.lastIndexOf('.');
		return dot > 0 ? name.substring(0, dot) : name;
	}

	// ── Teardown ──────────────────────────────────────────────────────────────

	public void stop() throws InterruptedException {
		if (pipelineClient != null)
			pipelineClient.shutdown();
		if (tensorPipelineClient != null)
			tensorPipelineClient.shutdown();
		nodesExitedEarly(processes).forEach(log::warning);
		// Every node is told to stop before any is waited on, so they exit in parallel.
		processes.forEach(ClusterHarness::closeStdin);
		for (Process proc : processes)
			stopNode(proc, NODE_STOP_GRACE_MS);
		processes.clear();
		log.info("Cluster stopped (" + parallelismType + " mode)");
	}

	@Override
	public void close() throws Exception {
		stop();
	}

	// ── Private ───────────────────────────────────────────────────────────────

	private Process launchNode(String nodeId, int port) throws IOException {
		String javaExe = ProcessHandle.current().info().command()
				.orElse(Path.of(System.getProperty("java.home"), "bin", "java").toString());

		String classpath = System.getProperty("java.class.path");
		boolean verbose = "true".equalsIgnoreCase(System.getProperty("JUNO_VERBOSE"));

		// Inherit heap from coordinator via -Djuno.node.heap=<size>; otherwise derive
		// it from the model file as the launchers do. Large models (phi-3.5-mini,
		// Llama-7B) need >=6g on node-0 which eagerly dequantises token_embd.weight
		// to float[vocabSize * hiddenDim], and a tensor-parallel node loads every layer.
		String nodeHeap = NodeHeapSize.resolve(System.getProperty(NodeHeapSize.PROPERTY), modelPath);

		// --add-modules jdk.incubator.vector: Vector API is still incubating as
		// of JDK 25/26 (JEP 508 / JEP 529) -- required in each forked node JVM
		// for the SIMD CPU quantized-matmul kernels (VectorQuantKernels). Each
		// node process needs this independently since it is a separate JVM,
		// not inherited from the coordinator process. Falls back to scalar
		// automatically if absent, so this is a performance flag, not a
		// correctness requirement.
		java.util.List<String> cmd = new java.util.ArrayList<>(java.util.List.of(javaExe, "--enable-preview",
				"--enable-native-access=ALL-UNNAMED", "--add-modules", "jdk.incubator.vector",
				"-Xms512m", "-Xmx" + nodeHeap, "-XX:+UseZGC"));

		// Partition cores across node JVMs so they do not fight over ForkJoinPool.
		// Without this, each JVM grabs availableProcessors()-1 threads, causing
		// N_nodes × (cores-1) threads to contend for the same physical cores.
		int coresPerNode = Math.max(1, Runtime.getRuntime().availableProcessors() / specs.size());
		cmd.add("-Djava.util.concurrent.ForkJoinPool.common.parallelism=" + coresPerNode);
		// CPU matmul threads per node: --threads (recorded as -Djuno.threads by
		// ConsoleMain) applies to every node; without it each node takes the same
		// even share of the cores as the common pool above.
		cmd.add("-D" + cab.ml.juno.node.CpuThreads.PROPERTY + "=" + nodeThreads(coresPerNode));

		// JUNO_JVM_OPTS: optional, space-separated extra JVM arguments, same
		// mechanism as scripts/run.sh and scripts/run.bat use for the
		// coordinator JVM. Each forked node JVM here needs it applied
		// independently too, since it is a separate process not inherited
		// from the coordinator.
		String extraJvmOpts = System.getenv("JUNO_JVM_OPTS");
		if (extraJvmOpts != null && !extraJvmOpts.isBlank()) {
			for (String opt : extraJvmOpts.trim().split("\\s+")) {
				cmd.add(opt);
			}
		}

		// Propagate byte-order to node JVMs so ActivationCodec selects the same impl.
		String byteOrder = System.getProperty("juno.byteOrder", "BE");
		cmd.add("-Djuno.byteOrder=" + byteOrder);

		// JFR on the node JVM — records MatVec / ForwardPass events that fire here.
		// The node gets the same settings file the coordinator records under, so the
		// two files merge into one comparable measurement rather than two taken at
		// different instrumentation overheads.
		if (jfrDuration != null && jfrTimestamp != null) {
			String stem = modelPath != null ? stemOf(modelPath) : "model";
			String nodeJfrFile = "juno-" + nodeId + "-" + stem + "-" + jfrTimestamp + ".jfr";
			Path settings = JunoJfrSettings.fileForForkedJvm();
			cmd.add("-XX:StartFlightRecording=duration=" + jfrDuration
					+ ",filename=" + nodeJfrFile
					+ ",settings=" + (settings != null ? settings.toAbsolutePath() : JunoJfrSettings.fallbackName())
					+ ",dumponexit=true");
		}

		// LoRA adapter overlay — propagate to node JVM so EmbeddedNodeServer loads the
		// .lora file when building its ForwardPassHandler shard. Without this the
		// forked JVM starts with loraPlayPath=null and runs the bare base model.
		if (loraPlayPath != null && !loraPlayPath.isBlank()) {
			cmd.add("-Djuno.lora.play.path=" + loraPlayPath);
		}
		if (loraServe != null && !loraServe.isBlank())
			cmd.add("-D" + cab.ml.juno.node.LoraMmqPolicy.SERVE_PROPERTY + "=" + loraServe);

		cmd.addAll(nodeSettings());

		// Health reporter: each node JVM pushes its own heap stats to the sidecar.
		if (healthUrl != null) {
			cmd.add("-Djuno.health.url=" + healthUrl);
		}

		// JUNO_NODE_LOG_DIR: the node's stderr, its warnings and its JVM error file go to that folder.
		Path logDir = nodeLogDir(System.getenv(NODE_LOG_DIR_ENV));
		if (!verbose)
			cmd.add("-Djava.util.logging.config.file=" + quietLoggingConfig(logDir != null).toAbsolutePath());
		cmd.addAll(nodeErrorFileOptions(logDir));

		cmd.addAll(nodeLifecycleProperties());

		cmd.addAll(java.util.List.of("-cp", classpath, NodeMain.class.getName(), nodeId, String.valueOf(port)));
		if (modelPath != null)
			cmd.add(modelPath);

		ProcessBuilder pb = new ProcessBuilder(cmd);
		pb.redirectErrorStream(false);
		pb.redirectError(nodeStderr(logDir, nodeId, port, verbose));
		Process proc = pb.start();
		log.info("Forked JVM for node [" + nodeId + "] PID=" + proc.pid());
		return proc;
	}

	private static void waitForReady(Process proc, String expectedNodeId) throws IOException, InterruptedException {

		long deadline = System.currentTimeMillis() + NODE_STARTUP_TIMEOUT_MS;
		try (BufferedReader reader = new BufferedReader(new InputStreamReader(proc.getInputStream()))) {

			String line;
			while ((line = reader.readLine()) != null) {
				log.fine("[" + expectedNodeId + "] stdout: " + line);
				if (line.startsWith("READY:" + expectedNodeId)) {
					return;
				}
				if (System.currentTimeMillis() > deadline) {
					throw new IOException("Node [" + expectedNodeId + "] did not become ready within "
							+ NODE_STARTUP_TIMEOUT_MS + " ms");
				}
				if (!proc.isAlive()) {
					throw new IOException("Node [" + expectedNodeId + "] process died before becoming ready (exit="
							+ proc.exitValue() + ")\n" + drainStderr(proc));
				}
			}
		}

		String stderr = drainStderr(proc);
		throw new IOException("Node [" + expectedNodeId + "] stdout closed without READY signal"
				+ (stderr.isBlank() ? "" : "\nNode stderr:\n" + stderr));
	}

	private static String drainStderr(Process proc) {
		try {
			var errStream = proc.getErrorStream();
			if (errStream == null || errStream.available() == 0) {
				Path logDir = nodeLogDir(System.getenv(NODE_LOG_DIR_ENV));
				return logDir != null ? "(stderr in " + logDir + ")"
						: "(stderr discarded — rerun with --verbose for details)";
			}
			byte[] bytes = errStream.readAllBytes();
			return new String(bytes, java.nio.charset.StandardCharsets.UTF_8).strip();
		} catch (Exception e) {
			return "(could not read stderr: " + e.getMessage() + ")";
		}
	}

	/** The folder {@link #NODE_LOG_DIR_ENV} names, or {@code null} when it is unset or blank. */
	static Path nodeLogDir(String value) {
		return value == null || value.isBlank() ? null : Path.of(value.strip());
	}

	/** The JVM options that put a forked node's error file in {@code dir}; none without a folder. */
	static List<String> nodeErrorFileOptions(Path dir) {
		return dir == null ? List.of() : List.of("-XX:ErrorFile=" + dir.resolve("hs_err_pid%p.log"));
	}

	/**
	 * Where a forked node's standard error goes. With a folder: appended to {@code <dir>/<node id>.log}, after a
	 * line naming the node, its port and the time, so the file holds every start of that node in one run. Without
	 * one: this JVM's standard error with {@code verbose}, else nowhere.
	 */
	static ProcessBuilder.Redirect nodeStderr(Path dir, String nodeId, int port, boolean verbose) throws IOException {
		if (dir == null)
			return verbose ? ProcessBuilder.Redirect.INHERIT : ProcessBuilder.Redirect.DISCARD;
		Files.createDirectories(dir);
		Path file = dir.resolve(nodeId + ".log");
		Files.writeString(file, "--- " + nodeId + " on port " + port + ", started " + Instant.now()
				+ System.lineSeparator(), StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
		return ProcessBuilder.Redirect.appendTo(file.toFile());
	}

	/**
	 * The logging configuration of a node started without {@code JUNO_VERBOSE}: nothing, or with
	 * {@code keepWarnings} warnings and errors to standard error, where {@link #nodeStderr} keeps them, so a
	 * failure the node or its gRPC server logs reaches the file.
	 */
	static Path quietLoggingConfig(boolean keepWarnings) throws IOException {
		Path q = Files.createTempFile("juno-quiet-", ".properties");
		q.toFile().deleteOnExit();
		Files.writeString(q, keepWarnings
				? String.join(System.lineSeparator(), "handlers=java.util.logging.ConsoleHandler", ".level=WARNING",
						"java.util.logging.ConsoleHandler.level=WARNING", "")
				: String.join(System.lineSeparator(), "handlers=", ".level=OFF", ""), StandardCharsets.UTF_8);
		return q;
	}

	/**
	 * A line for each node that exited before the cluster asked it to stop. Such a node died, and the
	 * coordinator saw only a closed connection.
	 */
	static List<String> nodesExitedEarly(List<Process> procs) {
		return procs.stream().filter(p -> !p.isAlive())
				.map(p -> "Node PID " + p.pid() + " exited with code " + p.exitValue() + " before the cluster stopped it")
				.toList();
	}

	/**
	 * The properties every forked node gets: it listens on loopback only ({@link NodeBindAddress}), since this
	 * harness dials it at {@code localhost}, and it exits through its shutdown hooks when its standard input closes
	 * ({@link ParentPipeWatch}).
	 */
	static List<String> nodeLifecycleProperties() {
		return List.of("-D" + NodeBindAddress.PROPERTY + "=" + NodeBindAddress.loopback(),
				"-D" + ParentPipeWatch.PROPERTY + "=true");
	}

	/**
	 * Stops one forked node: closes its standard input, which the node takes as the signal to exit through its
	 * shutdown hooks, and destroys it only if it has not exited within {@code graceMs}. Destroying it first would
	 * be SIGTERM on Linux but a forced termination on Windows, where the node's hooks (the gRPC drain, its JFR
	 * recording's dump on exit) never run.
	 *
	 * @return the node's exit code, or -1 if it was still running after it was destroyed
	 */
	static int stopNode(Process proc, long graceMs) throws InterruptedException {
		closeStdin(proc);
		if (!proc.waitFor(graceMs, TimeUnit.MILLISECONDS)) {
			log.warning("Node PID " + proc.pid() + " did not exit within " + graceMs
					+ " ms of its standard input closing; destroying it");
			proc.destroy();
			if (!proc.waitFor(5, TimeUnit.SECONDS)) {
				proc.destroyForcibly();
				proc.waitFor(5, TimeUnit.SECONDS);
			}
		}
		return proc.isAlive() ? -1 : proc.exitValue();
	}

	private static void closeStdin(Process proc) {
		try {
			proc.getOutputStream().close();
		} catch (IOException e) {
			// already closed: the node is exiting
		}
	}

	/**
	 * The launch's settings a forked node needs, as {@code -Dkey=value}: each one the console stored as a system
	 * property and node code reads. The environment is inherited, a flag is not.
	 */
	static java.util.List<String> nodeSettings() {
		java.util.List<String> cmd = new java.util.ArrayList<>();
		// KV cache element types — ConsoleMain sets these as system properties on the
		// coordinator; forked nodes are separate JVMs and must receive -D explicitly
		// (env inheritance alone is not enough when the user passed CLI flags).
		forwardSysProp(cmd, cab.ml.juno.kvcache.CacheTypeOptions.ENV_K);
		forwardSysProp(cmd, cab.ml.juno.kvcache.CacheTypeOptions.ENV_V);
		forwardSysProp(cmd, cab.ml.juno.kvcache.ServeScheduleOptions.ENV);
		forwardSysProp(cmd, cab.ml.juno.kvcache.KvPageSizeOptions.ENV);
		forwardSysProp(cmd, cab.ml.juno.node.GpuLayerOffload.ENV_PROPERTY);
		forwardSysProp(cmd, cab.ml.juno.node.MmqOptions.ENV_PROPERTY);
		forwardSysProp(cmd, cab.ml.juno.node.GpuAttentionOptions.ENV_PROPERTY);
		forwardSysProp(cmd, cab.ml.juno.node.GpuResidencyOptions.ENV_PROPERTY);
		forwardSysProp(cmd, cab.ml.juno.node.PrefillRegionOptions.ENV_PROPERTY);
		forwardSysProp(cmd, cab.ml.juno.node.BatchDecodeRegionOptions.ENV_PROPERTY);
		// Session saves: each node writes its own layers under the coordinator's --session-dir (node-pinned files).
		forwardSysProp(cmd, cab.ml.juno.kvcache.SessionDirOptions.ENV);
		// --mmap-weights: each node maps (or reads) its own layer range of the model file.
		forwardSysProp(cmd, cab.ml.juno.node.WeightMapping.PROPERTY);
		// NodeMain's backend switch (default true: the GPU wherever one is usable), so a caller can keep the
		// forked nodes on the CPU.
		forwardSysProp(cmd, "JUNO_USE_GPU");
		return cmd;
	}

	/** Append {@code -Dkey=value} when the coordinator JVM has a non-blank property. */
	private static void forwardSysProp(java.util.List<String> cmd, String key) {
		String v = System.getProperty(key);
		if (v != null && !v.isBlank())
			cmd.add("-D" + key + "=" + v);
	}

	private record NodeSpec(String nodeId, String host, int port, ProcessPipelineClient.ShardConfig pipelineShard) {
	}

	/**
	 * CPU matmul threads for one forked node: the {@code --threads} value when one
	 * was given ({@code -Djuno.threads} or {@code JUNO_THREADS}), else
	 * {@code evenShare}.
	 */
	static int nodeThreads(int evenShare) {
		String explicit = System.getProperty(cab.ml.juno.node.CpuThreads.PROPERTY);
		if (explicit == null || explicit.isBlank())
			explicit = System.getenv(cab.ml.juno.node.CpuThreads.ENV);
		if (explicit != null && !explicit.isBlank()) {
			try {
				int n = Integer.parseInt(explicit.strip());
				if (n >= 1)
					return n;
			} catch (NumberFormatException ignored) {
				// ConsoleMain has already refused it; fall back to the even share
			}
		}
		return evenShare;
	}
}