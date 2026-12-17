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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import cab.ml.juno.lora.LoraAdapterConfig;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraAdamOptimizer;
import cab.ml.juno.lora.LoraLearningRateSchedule;
import cab.ml.juno.lora.LoraMode;
import cab.ml.juno.node.DoraInitializer;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.LoraInitializer;
import cab.ml.juno.node.LoraTrainingHandler;
import cab.ml.juno.node.LoraTrainingHandlerFactory;
import cab.ml.juno.node.LoraMicrobatch;
import cab.ml.juno.node.LoraTrainDevice;
import cab.ml.juno.node.MatVec;
import cab.ml.juno.node.QaLoraInitializer;
import cab.ml.juno.node.ShardContext;
import cab.ml.juno.registry.ShardAssignment;
import cab.ml.juno.tokenizer.GgufTokenizer;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Programmatic LoRA fine-tuning on a single full-model shard (same layout as the
 * {@code ./juno lora} REPL).
 *
 * <p>CPU work runs on the JVM's CPU matmul threads: {@code -Djuno.threads}, else
 * {@code JUNO_THREADS}, else every available processor; an embedder can change
 * it at any time with {@link cab.ml.juno.node.CpuThreads#setThreads(int)}.
 */
public final class LoraTrainer implements AutoCloseable {

	/** Outcome of {@link #trainRawTextUntil} / {@link #trainQaPairUntil}. */
	public record TrainUntilResult(float finalLoss, int iterations, boolean targetReached) {
	}

	private final LoraTrainingHandler handler;
	private final Tokenizer tokenizer;
	private final LoraAdamOptimizer optimizer;
	private final LoraAdapterSet adapters;
	private final Path adapterPath;
	private final Path modelPath;
	private final LoraTrainingConfig config;
	private final LlamaConfig modelConfig;
	private LoraProfiler profiler;
	private LoraDatasetReport lastReport;

	private LoraTrainer(LoraTrainingHandler handler, Tokenizer tokenizer, LoraAdamOptimizer optimizer,
			LoraAdapterSet adapters, Path adapterPath, Path modelPath, LoraTrainingConfig config,
			LlamaConfig modelConfig) {
		this.handler = handler;
		this.tokenizer = tokenizer;
		this.optimizer = optimizer;
		this.adapters = adapters;
		this.adapterPath = adapterPath;
		this.modelPath = modelPath;
		this.config = config;
		this.modelConfig = modelConfig;
	}

	/**
	 * Legacy open: qv targets, accumulation 1, clipping disabled, legacy-normal init.
	 */
	public static LoraTrainer open(Path modelPath, Path adapterPath, int rank, float alpha, double lr)
			throws IOException {
		return open(modelPath, adapterPath, LoraTrainingConfig.builder().adapterConfig(LoraAdapterConfig.legacy(rank, alpha))
				.learningRate(lr).targets("qv").gradientAccumulationSteps(1).maxGradNorm(0f).build());
	}

	public static LoraTrainer open(Path modelPath, Path adapterPath, LoraTrainingConfig config) throws IOException {
		LlamaConfig cfg;
		Tokenizer tokenizer;
		LoraAdapterSet adapters;
		Path ap = adapterPath != null ? adapterPath : defaultAdapterPath(modelPath);
		// The architecture first, so it is the reason given when a file fails more than one check.
		cab.ml.juno.node.ModelFileGate.requireLoadable(modelPath);
		if (cab.ml.juno.node.ModelFileGate.isEncoder(modelPath) || cab.ml.juno.node.Rerankers.isReranker(modelPath))
			throw new cab.ml.juno.node.UnsupportedModelException(EncoderSurfaces.decide(EncoderSurfaces.Mode.LORA_TRAIN,
					new EncoderSurfaces.Flags(false, false, null, null, false, null, null, null), modelPath.getFileName().toString(), cab.ml.juno.node.Rerankers.isReranker(modelPath)).refusal());
		try (GgufReader r = GgufReader.open(modelPath)) {
			cfg = LlamaConfig.from(r);
			tokenizer = GgufTokenizer.load(r);
			if (Files.exists(ap)) {
				adapters = LoraAdapterSet.load(ap);
				LoraInitializer.validate(adapters, cfg);
				DoraInitializer.verifyFingerprints(r, adapters);
				DoraInitializer.attachMissingDoraState(r, cfg, adapters);
				QaLoraInitializer.verifyFingerprints(r, adapters);
			} else if (config.mode() == LoraMode.DORA) {
				adapters = DoraInitializer.create(r, cfg, config.targets(), config.adapterConfig(),
						new Random(config.seed()));
			} else if (config.mode() == LoraMode.QA_LORA) {
				adapters = QaLoraInitializer.create(r, cfg, config.targets(), config.adapterConfig(),
						new Random(config.seed()), config.groupWidth(), config.mergeCapability());
			} else {
				adapters = LoraInitializer.create(cfg, config.targets(), config.adapterConfig(),
						new Random(config.seed()));
			}
		}

		ShardAssignment assignment = new ShardAssignment("lora-node", "localhost", 0, 0, cfg.numLayers(), true, true);
		ShardContext ctx = ShardContext.from(assignment, cfg.vocabSize(), cfg.hiddenDim(), cfg.numHeads());
		LoraMicrobatch.apply(config.microbatch());
		MatVec backend = LoraTrainDevice.selectBackend(config.trainDevice());
		LoraTrainingHandler handler = LoraTrainingHandlerFactory.create(modelPath, ctx, adapters, backend);
		LoraAdamOptimizer optimizer = new LoraAdamOptimizer(config.learningRate(), 0.9, 0.999, 1e-8,
				config.weightDecay(), config.loraPlusRatio());
		LoraTrainingConfig enriched = enrichMetricsLabels(config, cfg.architecture(),
				LoraTrainDevice.labelFor(backend));
		return new LoraTrainer(handler, tokenizer, optimizer, adapters, ap, modelPath, enriched, cfg);
	}

	/** Fill architecture / resolved train-device for JFR identity when blank. */
	static LoraTrainingConfig enrichMetricsLabels(LoraTrainingConfig config, String architecture) {
		return enrichMetricsLabels(config, architecture, config.trainDevice());
	}

	static LoraTrainingConfig enrichMetricsLabels(LoraTrainingConfig config, String architecture,
			String resolvedTrainDevice) {
		String arch = config.architecture() != null && !config.architecture().isBlank() ? config.architecture()
				: (architecture != null ? architecture : "");
		String device = resolvedTrainDevice != null && !resolvedTrainDevice.isBlank() ? resolvedTrainDevice
				: config.trainDevice();
		if (arch.equals(config.architecture()) && device.equals(config.trainDevice()))
			return config;
		return LoraTrainingConfig.builder().adapterConfig(config.adapterConfig()).targets(config.targets())
				.learningRate(config.learningRate()).gradientAccumulationSteps(config.gradientAccumulationSteps())
				.maxGradNorm(config.maxGradNorm()).lrSchedule(config.lrSchedule())
				.minLearningRate(config.minLearningRate()).warmupUpdates(config.warmupUpdates())
				.weightDecay(config.weightDecay()).loraPlusRatio(config.loraPlusRatio()).dropout(config.dropout())
				.seed(config.seed()).validationSplit(config.validationSplit())
				.validationPatience(config.validationPatience()).validationMinDelta(config.validationMinDelta())
				.restoreBest(config.restoreBest()).groupWidth(config.groupWidth())
				.mergeCapability(config.mergeCapability()).architecture(arch).trainDevice(device)
				.microbatch(config.microbatch()).chunkTokens(config.chunkTokens())
				.maxTrainTokens(config.maxTrainTokens()).build();
	}

	/**
	 * Train on raw text. Returns the token-weighted mean loss of the last
	 * completed optimizer update (final partial group included).
	 */
	/**
	 * Profiles what this adapter learns with an embedding model, as {@code ./juno lora --profile-model} does: every
	 * training call first embeds its examples (a Q&amp;A pair's question, or each paragraph of raw text) and, for two
	 * or more, writes {@code <adapter>.dataset-report.json} ({@link #lastDatasetReport()}); {@link #save()} also
	 * writes {@code <adapter>.profile.json}.
	 *
	 * @param embeddingModel an embedding model's GGUF (not a reranker, not a chat model)
	 * @throws cab.ml.juno.node.UnsupportedModelException when it is not an embedding model
	 * @throws IllegalArgumentException                   when the adapter's existing profile comes from another
	 *                                                    encoder
	 */
	public LoraTrainer profileWith(Path embeddingModel, LoraProfileOptions options) throws IOException {
		profiler = LoraProfiler.open(embeddingModel, adapterPath, options);
		return this;
	}

	/** {@link #profileWith(Path, LoraProfileOptions)} with the default options and the training seed. */
	public LoraTrainer profileWith(Path embeddingModel) throws IOException {
		return profileWith(embeddingModel, LoraProfileOptions.defaults().withSeed(config.seed()));
	}

	/** The dataset report of the last training call with two or more examples (null without a profile model). */
	public LoraDatasetReport lastDatasetReport() {
		return lastReport;
	}

	/** The profile of everything trained so far (null without a profile model or before any training). */
	public LoraProfile profile() {
		return profiler == null ? null : profiler.profile();
	}

	private LoraProfiler.Batch profileBefore(List<String> examples) {
		if (profiler == null || examples.isEmpty())
			return null;
		try {
			LoraProfiler.Batch b = profiler.before(examples);
			if (b.report() != null)
				lastReport = b.report();
			return b;
		} catch (IOException e) {
			throw new java.io.UncheckedIOException("the dataset report could not be written: " + e.getMessage(), e);
		}
	}

	private void profileTrained(LoraProfiler.Batch b) {
		if (b != null)
			profiler.trained(b);
	}

	private static List<String> questions(List<LoraQaFile.Pair> pairs) {
		return pairs.stream().map(LoraQaFile.Pair::q).toList();
	}

	public float trainRawText(String text, int stepsPerChunk, int chunkTokens) {
		int[] allTokens = tokenizer.encode(text);
		if (allTokens.length < 2)
			return Float.NaN;
		LoraProfiler.Batch profiled = profileBefore(LoraProfiler.textExamples(text));

		List<LoraTrainingSequences.MaskedChunk> chunks = LoraTrainingSequences.chunk(allTokens,
				LoraTrainingSequences.allTrueMask(allTokens.length), chunkTokens);
		LoraLearningRateSchedule schedule = LoraTrainingLoop.buildSchedule(config,
				LoraTrainingLoop.plannedUpdates(chunks.size(), config.gradientAccumulationSteps(), stepsPerChunk));
		float lastLoss = Float.NaN;
		for (int pass = 0; pass < stepsPerChunk; pass++)
			lastLoss = LoraTrainingLoop.runTrainPass(chunks, config, adapters, optimizer,
					(tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx), schedule);
		profileTrained(profiled);
		return lastLoss;
	}

	public float trainQaPair(String question, String answer, String modelTypeKey, int stepsPerChunk) {
		LoraProfiler.Batch profiled = profileBefore(List.of(question));
		List<LoraTrainingLoop.TrainUnit> units = qaUnits(question, answer, modelTypeKey);
		List<LoraTrainingSequences.MaskedChunk> chunks = new ArrayList<>();
		for (var u : units)
			chunks.addAll(LoraTrainingSequences.chunk(u.tokens(), u.lossMask(), config.chunkTokens()));
		LoraLearningRateSchedule schedule = LoraTrainingLoop.buildSchedule(config,
				LoraTrainingLoop.plannedUpdates(chunks.size(), config.gradientAccumulationSteps(), stepsPerChunk));
		float lastLoss = Float.NaN;
		for (int pass = 0; pass < stepsPerChunk; pass++)
			lastLoss = LoraTrainingLoop.runTrainPass(chunks, config, adapters, optimizer,
					(tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx), schedule);
		profileTrained(profiled);
		return lastLoss;
	}

	/**
	 * Train on raw text until {@code lossTarget} is reached or {@code maxIters} passes
	 * are exhausted. Each pass runs token-weighted accumulation over all chunks.
	 */
	public TrainUntilResult trainRawTextUntil(String text, float lossTarget, int maxIters, int chunkTokens) {
		return LoraTrainingLoop.toLegacy(trainRawTextUntilResult(text, lossTarget, maxIters, chunkTokens, 0.25f));
	}

	public LoraTrainingLoop.TrainingResult trainRawTextUntilResult(String text, float lossTarget, int maxIters,
			int chunkTokens, float earlyStopGuard) {
		int[] allTokens = tokenizer.encode(text);
		if (allTokens.length < 2)
			return new LoraTrainingLoop.TrainingResult(Float.NaN, Float.NaN, Float.NaN, 0, -1, 0,
					LoraTrainingLoop.StopReason.NO_DATA, true, "too few tokens");
		LoraProfiler.Batch profiled = profileBefore(LoraProfiler.textExamples(text));
		List<LoraTrainingLoop.TrainUnit> units = List
				.of(new LoraTrainingLoop.TrainUnit(allTokens, LoraTrainingSequences.allTrueMask(allTokens.length)));
		LoraTrainingLoop.TrainingResult result = LoraTrainingLoop.train(units, config, adapters, optimizer,
				(tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx),
				(tokens, mask) -> handler.evaluateLoss(tokens, mask), lossTarget, maxIters, earlyStopGuard,
				chunkTokens);
		profileTrained(profiled);
		return result;
	}

	/**
	 * Train a single Q&amp;A fact until {@code lossTarget} is reached or {@code maxIters} passes
	 * are exhausted. Uses completion-only loss (answer tokens), not the user prompt.
	 */
	public TrainUntilResult trainQaPairUntil(String question, String answer, String modelTypeKey, float lossTarget,
			int maxIters) {
		return LoraTrainingLoop.toLegacy(
				trainQaPairUntilResult(question, answer, modelTypeKey, lossTarget, maxIters, 0.25f));
	}

	public LoraTrainingLoop.TrainingResult trainQaPairUntilResult(String question, String answer, String modelTypeKey,
			float lossTarget, int maxIters, float earlyStopGuard) {
		LoraProfiler.Batch profiled = profileBefore(List.of(question));
		LoraTrainingLoop.TrainingResult result = LoraTrainingLoop.train(qaUnits(question, answer, modelTypeKey),
				config, adapters, optimizer, (tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx),
				(tokens, mask) -> handler.evaluateLoss(tokens, mask), lossTarget, maxIters, earlyStopGuard);
		profileTrained(profiled);
		return result;
	}

	/**
	 * Train many Q&amp;A facts in one loop until {@code lossTarget} or {@code maxIters}.
	 * Each pair expands to the same four chat-templated variants as
	 * {@link #trainQaPairUntilResult}.
	 */
	public LoraTrainingLoop.TrainingResult trainQaPairsUntilResult(List<LoraQaFile.Pair> pairs, String modelTypeKey,
			float lossTarget, int maxIters, float earlyStopGuard) {
		LoraProfiler.Batch profiled = profileBefore(questions(pairs));
		List<LoraTrainingLoop.TrainUnit> units = new ArrayList<>();
		for (LoraQaFile.Pair pair : pairs)
			units.addAll(qaUnits(pair.q(), pair.a(), modelTypeKey));
		LoraTrainingLoop.TrainingResult result = LoraTrainingLoop.train(units, config, adapters, optimizer,
				(tokens, mask, ctx) -> handler.computeGradients(tokens, mask, ctx),
				(tokens, mask) -> handler.evaluateLoss(tokens, mask), lossTarget, maxIters, earlyStopGuard);
		profileTrained(profiled);
		return result;
	}

	private List<LoraTrainingLoop.TrainUnit> qaUnits(String question, String answer, String modelTypeKey) {
		List<LoraTrainingLoop.TrainUnit> units = new ArrayList<>();
		for (var seq : LoraTrainingSequences.buildQaVariants(tokenizer, question, answer, modelTypeKey))
			units.add(new LoraTrainingLoop.TrainUnit(seq.tokens(), seq.lossMask()));
		return units;
	}

	/**
	 * Recreate adapters from the training config (full reinitialization of A and B)
	 * and persist them so the next open does not reload stale weights. DoRA also
	 * rereads base row norms and fingerprints.
	 */
	public void resetAdapters() throws IOException {
		LoraAdapterSet fresh;
		try (GgufReader r = GgufReader.open(modelPath)) {
			if (config.mode() == LoraMode.DORA)
				fresh = DoraInitializer.create(r, modelConfig, config.targets(), config.adapterConfig(),
						new Random(config.seed()));
			else if (config.mode() == LoraMode.QA_LORA)
				fresh = QaLoraInitializer.create(r, modelConfig, config.targets(), config.adapterConfig(),
						new Random(config.seed()), config.groupWidth(), config.mergeCapability());
			else
				fresh = LoraInitializer.create(modelConfig, config.targets(), config.adapterConfig(),
						new Random(config.seed()));
		}
		adapters.resetFrom(fresh, new Random(config.seed()));
		optimizer.reset();
		if (profiler != null) {
			profiler.reset();
			lastReport = null;
			Files.deleteIfExists(LoraProfile.pathFor(adapterPath));
		}
		save();
	}

	public void save() throws IOException {
		Path parent = adapterPath.getParent();
		if (parent != null)
			Files.createDirectories(parent);
		adapters.save(adapterPath);
		if (profiler != null)
			profiler.writeProfile();
	}

	public LoraTrainingHandler handler() {
		return handler;
	}

	public LoraAdapterSet adapters() {
		return adapters;
	}

	public Path adapterPath() {
		return adapterPath;
	}

	public LoraTrainingConfig config() {
		return config;
	}

	public LoraAdamOptimizer optimizer() {
		return optimizer;
	}

	@Override
	public void close() {
		handler.releaseGpuResources();
	}

	/** @deprecated use {@link LoraTrainingSequences#chunk} */
	static List<int[]> chunkTokens(int[] withBos, int chunkTokens) {
		List<int[]> chunks = new ArrayList<>();
		for (var c : LoraTrainingSequences.chunk(withBos, LoraTrainingSequences.allTrueMask(withBos.length),
				chunkTokens))
			chunks.add(c.tokens());
		return chunks;
	}

	private static Path defaultAdapterPath(Path modelPath) {
		Path p = modelPath.toAbsolutePath();
		String name = p.getFileName().toString();
		int dot = name.lastIndexOf('.');
		String stem = dot > 0 ? name.substring(0, dot) : name;
		Path parent = p.getParent();
		return parent != null ? parent.resolve(stem + ".lora") : Path.of(stem + ".lora");
	}
}
