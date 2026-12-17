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

import cab.ml.juno.lora.LoraAdapterSet;

import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

import cab.ml.juno.api.grpc.ActivationDtype;
import cab.ml.juno.api.grpc.ForwardResponse;
import cab.ml.juno.api.grpc.LoadShardRequest;
import cab.ml.juno.api.grpc.SessionKvRequest;
import cab.ml.juno.api.grpc.SessionKvResponse;
import cab.ml.juno.api.grpc.LoadShardResponse;
import cab.ml.juno.api.grpc.NodeServiceGrpc;
import cab.ml.juno.api.grpc.NodeStatusRequest;
import cab.ml.juno.api.grpc.NodeStatusResponse;
import cab.ml.juno.api.grpc.UnloadShardRequest;
import cab.ml.juno.api.grpc.UnloadShardResponse;
import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.kvcache.LayerRange;
import cab.ml.juno.registry.ShardAssignment;
import io.grpc.Server;
import io.grpc.ServerBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;

/**
 * gRPC NodeService backed by LlamaTransformerHandler or Phi3TransformerHandler,
 * with compute backend selected by the {@code useGpu} flag (CudaMatVecBackend
 * or CpuMatVecBackend).
 *
 * Activation compression: Each ForwardRequest carries a dtype field that tells
 * this node how to decode the incoming activation bytes. The response
 * activation (for intermediate nodes) is compressed using the same dtype.
 * Final-node logits are always FLOAT32.
 */
public final class EmbeddedNodeServer {

	private static final Logger log = Logger.getLogger(EmbeddedNodeServer.class.getName());

	private final String nodeId;
	private final int port;
	private final InetAddress bindAddress; // null: every interface
	private final Server grpcServer;
	private final NodeServiceImpl serviceImpl; // retained so callers can wire optional extras

	// TinyLlama-1.1B shape constants (used when no model file is supplied)
	public static final int VOCAB_SIZE = 32_000;
	public static final int HIDDEN_DIM = 2_048;
	public static final int NUM_HEADS = 32;
	public static final int TOTAL_LAYERS = 22;

	/** Stub mode (no real model — used by integration tests). */
	public EmbeddedNodeServer(String nodeId, int port) {
		this(nodeId, port, null, true);
	}

	/**
	 * Real-model mode (GPU by default).
	 *
	 * @param modelPath path to a GGUF file, or null to fall back to stub mode.
	 */
	public EmbeddedNodeServer(String nodeId, int port, String modelPath) {
		this(nodeId, port, modelPath, true);
	}

	/**
	 * Real-model mode.
	 *
	 * @param modelPath path to a GGUF file, or null to fall back to stub mode.
	 * @param useGpu    when true use GPU if available; when false use CPU.
	 */
	public EmbeddedNodeServer(String nodeId, int port, String modelPath, boolean useGpu) {
		this(nodeId, port, modelPath, useGpu, ForwardPassHandlerLoader::load);
	}

	/**
	 * Real-model mode, listening on one address.
	 *
	 * @param modelPath   path to a GGUF file, or null to fall back to stub mode.
	 * @param useGpu      when true use GPU if available; when false use CPU.
	 * @param bindAddress the address to listen on, or null for every interface ({@link NodeBindAddress}).
	 */
	public EmbeddedNodeServer(String nodeId, int port, String modelPath, boolean useGpu, InetAddress bindAddress) {
		this(nodeId, port, modelPath, useGpu, ForwardPassHandlerLoader::load, bindAddress);
	}

	/** Real-model mode with the shard loader supplied, so tests can make a load fail in a chosen way. */
	EmbeddedNodeServer(String nodeId, int port, String modelPath, boolean useGpu, ShardLoader loader) {
		this(nodeId, port, modelPath, useGpu, loader, null);
	}

	private EmbeddedNodeServer(String nodeId, int port, String modelPath, boolean useGpu, ShardLoader loader,
			InetAddress bindAddress) {
		this.nodeId = nodeId;
		this.port = port;
		this.bindAddress = bindAddress;
		this.serviceImpl = new NodeServiceImpl(nodeId, modelPath, useGpu, loader);
		ServerBuilder<?> builder = bindAddress == null ? ServerBuilder.forPort(port)
				: NettyServerBuilder.forAddress(new InetSocketAddress(bindAddress, port));
		this.grpcServer = builder.addService(serviceImpl).build();
	}

	/** The addresses the started server listens on. */
	List<InetSocketAddress> listenAddresses() {
		return grpcServer.getListenSockets().stream().map(InetSocketAddress.class::cast).toList();
	}

	/** Loads a shard's forward-pass handler; {@link ForwardPassHandlerLoader#load} in production. */
	@FunctionalInterface
	interface ShardLoader {
		ForwardPassHandler load(Path modelPath, ShardContext context, MatVec backend, LoraAdapterSet adapters)
				throws IOException;
	}

	/**
	 * Wire a {@link cab.ml.juno.health.HealthReporter} so each gRPC forward-pass
	 * response accumulates its encoded payload size for throughput reporting. Call
	 * after {@link #start()} — thread-safe (volatile write).
	 */
	public void setHealthReporter(cab.ml.juno.health.HealthReporter reporter) {
		serviceImpl.setHealthReporter(reporter);
	}

	public void start() throws IOException {
		grpcServer.start();
		log.info("Node [" + nodeId + "] gRPC server started on "
				+ (bindAddress == null ? "every interface" : bindAddress.getHostAddress()) + ", port " + port);
		Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(() -> {
			try {
				stop();
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
			}
		}));
	}

	public void stop() throws InterruptedException {
		if (grpcServer != null)
			grpcServer.shutdown().awaitTermination(5, TimeUnit.SECONDS);
	}

	public void blockUntilShutdown() throws InterruptedException {
		if (grpcServer != null)
			grpcServer.awaitTermination();
	}

	// ── Stub handler (no model loaded) ───────────────────────────────────────

	/**
	 * Minimal no-op ForwardPassHandler used in stub mode only (no model path).
	 * Returns zero-filled arrays of the correct shape; never produces meaningful
	 * output. A node started with a real model never uses it: see
	 * {@link UnloadedShardHandler}. Not for use in tests — tests should use
	 * {@code CyclicForwardPassHandler} (node/src/test) which provides
	 * deterministic, inspectable results.
	 */
		private static final class StubForwardPassHandler implements ForwardPassHandler {
			@Override
			public ForwardResult forward(ForwardRequest request, ShardContext context) {
				long start = System.nanoTime();
				if (context.hasOutputProjection()) {
					return ForwardResult.logits(request.requestId(), new float[context.vocabSize()],
							System.nanoTime() - start);
				}
				return ForwardResult.activations(request.requestId(), new float[context.hiddenDim()],
						System.nanoTime() - start);
			}

			@Override
			public Optional<float[]> lastRmsHiddenForEmbedding(ForwardRequest request, ShardContext context) {
				if (!context.hasOutputProjection())
					return Optional.empty();
				return Optional.of(new float[context.hiddenDim()]);
			}

			@Override
			public boolean isReady() {
				return true;
			}
		}

	// ── gRPC service impl ─────────────────────────────────────────────────────

	private static final class NodeServiceImpl extends NodeServiceGrpc.NodeServiceImplBase {

		private static final long NODE_VRAM_BUDGET = 512L * 1024 * 1024;

		private final String nodeId;
		private final String modelPath; // null = stub mode
		private final boolean useGpu;
		private final ShardLoader loader;
		private final String loraPlayPath; // null = no LoRA adapter overlay at inference
		private final String loraServe; // null = no per-request adapters (--lora-serve)
		private volatile ForwardPassHandler handler;
		private volatile ShardContext context;
		/** The loaded shard's tensor-parallel rank and world size (1 in pipeline mode), for its session file label. */
		private volatile int tensorRank;
		private volatile int tensorWorldSize = 1;
		private volatile GpuContext gpuContext; // non-null only when handler is GPU
		@SuppressWarnings("unused")
		private volatile KVCacheManager kvCache;
		private volatile cab.ml.juno.health.HealthReporter healthReporter; // optional, set post-construction

		/**
		 * Wire a reporter for activation-throughput accounting. Thread-safe (volatile
		 * write).
		 */
		void setHealthReporter(cab.ml.juno.health.HealthReporter r) {
			this.healthReporter = r;
		}

		NodeServiceImpl(String nodeId, String modelPath, boolean useGpu, ShardLoader loader) {
			this.nodeId = nodeId;
			this.modelPath = modelPath;
			this.useGpu = useGpu;
			this.loader = loader;
			this.loraPlayPath = System.getProperty("juno.lora.play.path");
			this.loraServe = System.getProperty(LoraMmqPolicy.SERVE_PROPERTY);
			this.handler = placeholderHandler(); // replaced in loadShard() when a shard loads
			this.context = buildDefaultContext();
			this.kvCache = new KVCacheManager(new GpuKVCache(NODE_VRAM_BUDGET), new CpuKVCache(256));
			if (loraPlayPath != null)
				log.info("LoRA play-back enabled — will apply adapters from: " + loraPlayPath);
		}

		@Override
		public void forwardPass(cab.ml.juno.api.grpc.ForwardRequest request,
				StreamObserver<ForwardResponse> responseObserver) {
			try {
				// ── Decode incoming activation ──────────────────────────────
				byte[] rawBytes = request.getActivation().toByteArray();
				cab.ml.juno.node.ActivationDtype inDtype = fromProto(request.getDtype());
				cab.ml.juno.node.ForwardRequest nodeReq;

				if (context.hasEmbeddings()) {
					// First node: bytes are raw int32 token IDs
					java.nio.IntBuffer intBuf = java.nio.ByteBuffer.wrap(rawBytes).order(java.nio.ByteOrder.BIG_ENDIAN)
							.asIntBuffer();
					int[] tokenIds = new int[intBuf.remaining()];
					intBuf.get(tokenIds);
					nodeReq = cab.ml.juno.node.ForwardRequest.withTokens(request.getRequestId(), tokenIds,
							request.getSequencePos());
				} else {
					// Subsequent nodes: bytes are compressed activations
					float[] inputActivations = ActivationCodec.decode(rawBytes, inDtype);
					nodeReq = cab.ml.juno.node.ForwardRequest.withActivations(request.getRequestId(), inputActivations,
							request.getSequencePos());
				}

				if (request.getKvReservePositions() > 0)
					handler.reserveKv(request.getRequestId(), request.getKvReservePositions());
				// x_juno_loras travels with every pass; it holds for this pass only, so nothing outlives the request
				ForwardResult result;
				if (request.getLorasCount() == 0) {
					result = handler.forward(nodeReq, context);
				} else {
					java.util.List<cab.ml.juno.lora.LoraSelection.Entry> picks = new java.util.ArrayList<>();
					for (cab.ml.juno.api.grpc.LoraChoice c : request.getLorasList())
						picks.add(new cab.ml.juno.lora.LoraSelection.Entry(c.getName(), c.getScale()));
					LoraRequestSelections.shared().set(request.getRequestId(), cab.ml.juno.lora.LoraSelection.of(picks));
					try {
						result = handler.forward(nodeReq, context);
					} finally {
						LoraRequestSelections.shared().clear(request.getRequestId());
					}
				}

				// ── Encode outgoing activation ──────────────────────────────
				float[] outputFloats = result.isFinalNode() ? result.logits() : result.activations();

				// Final node always returns plain FLOAT32 logits (no loss allowed on vocab)
				cab.ml.juno.node.ActivationDtype outDtype = result.isFinalNode()
						? cab.ml.juno.node.ActivationDtype.FLOAT32
						: inDtype;

				byte[] encodedOutput = ActivationCodec.encode(outputFloats, outDtype);

				ForwardResponse response = ForwardResponse.newBuilder().setRequestId(request.getRequestId())
						.setActivation(com.google.protobuf.ByteString.copyFrom(encodedOutput))
						.setIsLastNode(result.isFinalNode()).setDtype(toProto(outDtype)).build();

				responseObserver.onNext(response);
				responseObserver.onCompleted();
				// Accumulate bytes sent for per-node throughput metric
				cab.ml.juno.health.HealthReporter hr = healthReporter;
				if (hr != null)
					hr.recordBytes(encodedOutput.length);
			} catch (Exception e) {
				responseObserver.onNext(ForwardResponse.newBuilder().setRequestId(request.getRequestId())
						.setError(e.getMessage() != null ? e.getMessage() : e.getClass().getName()).build());
				responseObserver.onCompleted();
			}
		}

		/** Hands the --lora-serve adapters to the shard's handler (a handler that cannot play them fails the load). */
		private void serveAdapters(LoraAdapterSet overlay) throws java.io.IOException {
			cab.ml.juno.lora.LoraAdapterCatalog catalog = cab.ml.juno.lora.LoraAdapterCatalog.load(overlay, loraServe);
			if (!(handler instanceof LoraServingHandler s))
				throw new IllegalStateException("--lora-serve: this shard's handler cannot play adapters per request ("
						+ handler.getClass().getSimpleName() + ")");
			s.serveAdapters(catalog);
			LoraRequestSelections.shared().serve(catalog.names());
			log.info("Serving LoRA adapters per request: " + catalog.names());
		}

		/** This node's label in its session files: its layer range, and its rank on a tensor-parallel node. */
		String sessionStage() {
			ShardContext c = context;
			String label = "layers-" + c.startLayer() + "-" + c.endLayer();
			return tensorWorldSize > 1 ? label + "-rank-" + tensorRank + "-of-" + tensorWorldSize : label;
		}

		@Override
		public void saveSessionKv(SessionKvRequest request, StreamObserver<SessionKvResponse> responseObserver) {
			sessionCall(request, responseObserver, true);
		}

		@Override
		public void restoreSessionKv(SessionKvRequest request, StreamObserver<SessionKvResponse> responseObserver) {
			sessionCall(request, responseObserver, false);
		}

		@Override
		public void dropSessionKv(SessionKvRequest request, StreamObserver<SessionKvResponse> responseObserver) {
			handler.evict(request.getSessionId());
			responseObserver.onNext(SessionKvResponse.newBuilder().setStage(sessionStage()).build());
			responseObserver.onCompleted();
		}

		/** Writes or reads this node's file under its own session directory; a refusal travels as reason and message. */
		private void sessionCall(SessionKvRequest request, StreamObserver<SessionKvResponse> responseObserver,
				boolean save) {
			String stage = sessionStage();
			SessionKvResponse.Builder out = SessionKvResponse.newBuilder().setStage(stage);
			try {
				java.nio.file.Path dir = cab.ml.juno.kvcache.SessionDirOptions.fromEnv()
						.orElseThrow(() -> new cab.ml.juno.kvcache.KvSessionFileException(
								cab.ml.juno.kvcache.KvSessionFileException.Reason.UNSUPPORTED,
								"node " + nodeId + " has no session directory (set "
										+ cab.ml.juno.kvcache.SessionDirOptions.ENV + ")"));
				int[] tokens = request.getTokensList().stream().mapToInt(Integer::intValue).toArray();
				cab.ml.juno.kvcache.KvSessionStamp stamp = new cab.ml.juno.kvcache.KvSessionStamp(request.getModel(),
						request.getAdapter(), stage, tokens);
				String name = SessionKvPart.fileName(request.getSessionId(), stage);
				java.nio.file.Path file = dir.resolve(name);
				long bytes;
				if (save) {
					java.nio.file.Files.createDirectories(dir);
					bytes = handler.saveKv(request.getSessionId(), stamp, file);
				} else {
					bytes = handler.restoreKv(request.getSessionId(), stamp, file);
				}
				out.setFile(name).setBytes(bytes);
			} catch (cab.ml.juno.kvcache.KvSessionFileException e) {
				out.setErrorReason(e.reason().name()).setError(e.getMessage());
			} catch (java.io.IOException | RuntimeException e) {
				log.log(java.util.logging.Level.WARNING, "Node [" + nodeId + "] session KV " + (save ? "save" : "restore")
						+ " failed for " + request.getSessionId(), e);
				out.setErrorReason(e instanceof java.io.IOException ? "IO" : "INTERNAL")
						.setError("node " + nodeId + ": " + (e.getMessage() != null ? e.getMessage() : e.getClass().getName()));
			}
			responseObserver.onNext(out.build());
			responseObserver.onCompleted();
		}

		@Override
		public void loadShard(LoadShardRequest request, StreamObserver<LoadShardResponse> responseObserver) {
			ShardAssignment assignment = new ShardAssignment(nodeId, "localhost", 0, request.getStartLayer(),
					request.getEndLayer(), request.getHasEmbeddings(), request.getHasOutputProjection());
			ShardContext newCtx = ShardContext.from(assignment, VOCAB_SIZE, HIDDEN_DIM, NUM_HEADS);
			tensorRank = request.getTensorRank();
			tensorWorldSize = Math.max(1, request.getTensorWorldSize());

			String msg;
			if (modelPath != null) {
				try {
					if (handler != null)
						handler.releaseGpuResources();
					// Close dedicated GpuContext before reload (no-op for process-shared).
					if (gpuContext != null) {
						gpuContext.close();
						gpuContext = null;
					}
					log.info("Loading real model from: " + modelPath + " (useGpu=" + useGpu + ")");
					log.info("Shard context: layers " + request.getStartLayer() + "-" + request.getEndLayer()
							+ " embeddings=" + request.getHasEmbeddings() + " outputProj="
							+ request.getHasOutputProjection());

					// Load LoRA adapters if configured (read-only, inference-only)
					LoraAdapterSet playAdapters = null;
					if (loraPlayPath != null && !loraPlayPath.isBlank()) {
						log.info("Loading LoRA adapters for inference: " + loraPlayPath);
						playAdapters = cab.ml.juno.lora.LoraPlaySpec.loadAndMerge(loraPlayPath);
						log.info("Loaded " + playAdapters.size() + " LoRA adapters");
					}
					// --lora-serve without --lora-play: the playback handler with no adapter of its own
					LoraAdapterSet loaded = playAdapters == null && loraServe != null && !loraServe.isBlank()
							? LoraAdapterSet.none()
							: playAdapters;

					boolean gpuAvailable = CudaAvailability.isAvailable() || RocmAvailability.isAvailable();
					if (useGpu && gpuAvailable) {
						int cudaDevice = Math.max(0, Integer.getInteger("juno.gpu.device",
								Integer.getInteger("juno.cuda.device", 0)));
						int devCount = CudaAvailability.isAvailable()
								? CudaAvailability.deviceCount() : RocmAvailability.deviceCount();
						if (cudaDevice >= devCount) {
							log.warning("juno.gpu.device=" + cudaDevice + " invalid — loading shard on CPU");
							handler = loader.load(Path.of(modelPath), newCtx,
									ForwardPassHandlerLoader.selectBackend(), loaded);
							msg = "Real shard loaded (CPU/CpuMatVec; invalid juno.gpu.device) layers "
									+ request.getStartLayer() + "–" + request.getEndLayer()
									+ (playAdapters != null ? "  +LoRA(" + playAdapters.size() + ")" : "");
						} else {
							gpuContext = GpuContext.shared(cudaDevice);
							handler = loader.load(Path.of(modelPath), newCtx,
									gpuContext.createMatVec(), loaded);
							msg = "Real shard loaded (GPU/" + gpuContext.backendLabel() + ", device " + cudaDevice + ") layers "
									+ (playAdapters != null ? "  +LoRA(" + playAdapters.size() + ")" : "");
						}
					} else {
						handler = loader.load(Path.of(modelPath), newCtx,
								ForwardPassHandlerLoader.selectBackend(), loaded);
						msg = "Real shard loaded (CPU/CpuMatVec) layers " + request.getStartLayer() + "–"
								+ request.getEndLayer()
								+ (playAdapters != null ? "  +LoRA(" + playAdapters.size() + ")" : "");
					}
					if (loraServe != null && !loraServe.isBlank())
						serveAdapters(playAdapters);
					log.info(msg);
				} catch (Exception | Error e) {
					// A node started with a real model must never fall back to stub output: report
					// the failure to the coordinator and refuse forward passes. Errors too: a heap
					// too small for the model fails with OutOfMemoryError, and left uncaught it
					// reaches the coordinator only as an unexplained UNKNOWN status. The handler
					// being loaded is unreachable by now, so reporting has the memory it needs.
					String cause = e instanceof Error ? e.toString()
							: e.getMessage() != null ? e.getMessage() : e.getClass().getName();
					log.severe("FAILED to load real model: " + cause);
					e.printStackTrace();
					if (handler != null)
						handler.releaseGpuResources();
					if (gpuContext != null) {
						gpuContext.close();
						gpuContext = null;
					}
					handler = new UnloadedShardHandler("Shard failed to load: " + cause);
					responseObserver.onNext(LoadShardResponse.newBuilder().setSuccess(false)
							.setMessage("Model load failed on node " + nodeId + " (layers " + request.getStartLayer()
									+ "–" + request.getEndLayer() + ", model " + Path.of(modelPath).getFileName()
									+ "): " + cause)
							.build());
					responseObserver.onCompleted();
					return;
				}
			} else {
				handler = new StubForwardPassHandler();
				msg = "Stub shard loaded layers " + request.getStartLayer() + "–" + request.getEndLayer();
			}
			context = newCtx;

			LayerRange range = LayerRange.of(request.getStartLayer(), request.getEndLayer());
			KVCacheManager newKvCache = new KVCacheManager(new GpuKVCache(NODE_VRAM_BUDGET), new CpuKVCache(256),
					range);
			kvCache = newKvCache;
			log.info("Node [" + nodeId + "] KVCache scoped to " + range);

			// Wire the adapter so the transformer handler writes through to the
			// KVCacheManager (GPU + CPU levels with eviction under budget pressure).
			NodeKVCacheAdapter adapter = new NodeKVCacheAdapter(newKvCache);
			if (handler instanceof LlamaTransformerHandler lh) {
				lh.setKvAdapter(adapter);
			} else if (handler instanceof Phi3TransformerHandler ph) {
				ph.setKvAdapter(adapter);
			}

			responseObserver.onNext(LoadShardResponse.newBuilder().setSuccess(true).setMessage(msg).build());
			responseObserver.onCompleted();
		}

		@Override
		public void unloadShard(UnloadShardRequest request, StreamObserver<UnloadShardResponse> responseObserver) {
			if (handler != null)
				handler.releaseGpuResources();
			handler = placeholderHandler();
			if (gpuContext != null) {
				gpuContext.close();
				gpuContext = null;
			}
			context = buildDefaultContext();
			responseObserver.onNext(UnloadShardResponse.newBuilder().setSuccess(true).build());
			responseObserver.onCompleted();
		}

		@Override
		public void getNodeStatus(NodeStatusRequest request, StreamObserver<NodeStatusResponse> responseObserver) {
			responseObserver.onNext(NodeStatusResponse.newBuilder().setNodeId(nodeId).setStatus("READY")
					.setVramTotalBytes(4L * 1024 * 1024 * 1024).setVramFreeBytes(3L * 1024 * 1024 * 1024)
					.setSeedScore(1.0).build());
			responseObserver.onCompleted();
		}

		// ── helpers ───────────────────────────────────────────────────────────

		/**
		 * Handler used while no shard is loaded: the fixed-output stub in stub mode (no
		 * model path), and a handler that refuses forward passes when a real model was
		 * requested.
		 */
		private ForwardPassHandler placeholderHandler() {
			return modelPath == null ? new StubForwardPassHandler()
					: new UnloadedShardHandler("Shard not loaded: no LoadShard has completed for " + modelPath);
		}

		private static ShardContext buildDefaultContext() {
			ShardAssignment full = new ShardAssignment("default", "localhost", 0, 0, TOTAL_LAYERS, true, true);
			return ShardContext.from(full, VOCAB_SIZE, HIDDEN_DIM, NUM_HEADS);
		}

		private static cab.ml.juno.node.ActivationDtype fromProto(ActivationDtype proto) {
			return switch (proto) {
			case FLOAT16 -> cab.ml.juno.node.ActivationDtype.FLOAT16;
			case INT8 -> cab.ml.juno.node.ActivationDtype.INT8;
			default -> cab.ml.juno.node.ActivationDtype.FLOAT32;
			};
		}

		private static ActivationDtype toProto(cab.ml.juno.node.ActivationDtype dtype) {
			return switch (dtype) {
			case FLOAT32 -> ActivationDtype.FLOAT32;
			case FLOAT16 -> ActivationDtype.FLOAT16;
			case INT8 -> ActivationDtype.INT8;
			};
		}
	}
}