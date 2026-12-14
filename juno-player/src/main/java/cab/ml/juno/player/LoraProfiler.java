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
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import cab.ml.juno.node.ModelFileGate;
import cab.ml.juno.node.RerankEncoder;
import cab.ml.juno.node.UnsupportedModelException;
import cab.ml.juno.player.models.ModelCatalog;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;

/**
 * Profiles a LoRA adapter's training set with an embedding model ({@code --profile-model}): before each training
 * command it embeds the examples and writes the dataset report; on save it writes the adapter profile over every
 * example trained since the adapter was created (or reset).
 *
 * <p>An example is a Q&amp;A pair's question, or a paragraph of raw text (paragraphs are separated by a blank line;
 * text without one is split into lines). An example longer than the encoder's context is embedded in pieces that
 * fit and their unit vectors averaged, so every example has one vector and nothing is cut. The model store's query
 * prefix of the encoder, if it has one, is put before every example (and is recorded in the profile, so a router
 * puts it before a prompt too).
 *
 * <p>When the adapter already has a profile, it must come from the same encoder (else the profiler refuses to
 * open) and the new examples are merged into it ({@link LoraProfile#merge}).
 */
public final class LoraProfiler {

	/** Examples embedded for one training command; {@code report} is null for fewer than two examples. */
	public record Batch(List<String> texts, List<float[]> vectors, LoraDatasetReport report) {
	}

	private final EncoderModel encoder;
	private final String encoderFile;
	private final String prefix;
	private final LoraProfileOptions options;
	private final Path adapter;
	private LoraProfile prior;
	private final List<float[]> session = new ArrayList<>();

	private LoraProfiler(EncoderModel encoder, String encoderFile, String prefix, LoraProfileOptions options,
			Path adapter, LoraProfile prior) {
		this.encoder = encoder;
		this.encoderFile = encoderFile;
		this.prefix = prefix;
		this.options = options;
		this.adapter = adapter;
		this.prior = prior;
	}

	/**
	 * Resolves {@code --profile-model}: an id of Juno's model list with capability {@code embedding} (downloaded
	 * into the model store when missing), else a file path.
	 *
	 * @throws IllegalArgumentException when the id is not an embedding model of the list, or the path does not exist
	 */
	public static Path resolve(String spec, PrintStream out) throws IOException, InterruptedException {
		ModelCatalog catalog = ModelCatalog.bundled();
		if (catalog.contains(spec)) {
			SupportedModel m = catalog.byId(spec);
			if (!"embedding".equals(m.capability()))
				throw new IllegalArgumentException("--profile-model " + spec + " is a " + m.capability()
						+ " model; it needs an embedding model, such as " + embeddingIds(catalog));
			return ModelStore.open().ensure(m, out);
		}
		Path p = Path.of(spec);
		if (!Files.isRegularFile(p))
			throw new IllegalArgumentException("--profile-model " + spec
					+ " is neither an embedding model of Juno's list " + embeddingIds(catalog) + " nor a file");
		return p;
	}

	private static List<String> embeddingIds(ModelCatalog catalog) {
		return catalog.models().stream().filter(m -> "embedding".equals(m.capability())).map(SupportedModel::id)
				.toList();
	}

	/**
	 * @param encoderFile an embedding model's GGUF
	 * @param adapter     the adapter checkpoint path; the profile and report are written beside it
	 * @throws UnsupportedModelException when the file is not an embedding model (a reranker or a chat model)
	 * @throws IllegalArgumentException  when the adapter's existing profile comes from another encoder
	 */
	public static LoraProfiler open(Path encoderFile, Path adapter, LoraProfileOptions options) throws IOException {
		String name = encoderFile.getFileName().toString();
		ModelFileGate.requireLoadable(encoderFile);
		if (!ModelFileGate.isEncoder(encoderFile))
			throw new UnsupportedModelException("--profile-model " + name
					+ " generates text; the adapter profile needs an embedding model");
		if (RerankEncoder.isReranker(encoderFile))
			throw new UnsupportedModelException("--profile-model " + name
					+ " is a reranker: it scores pairs and produces no embeddings; the adapter profile needs an "
					+ "embedding model");
		EncoderModel encoder = EncoderModel.load(encoderFile);
		String prefix = ModelCatalog.bundled().byFile(name).filter(m -> "embedding".equals(m.capability()))
				.map(SupportedModel::queryPrefix).filter(p -> p != null).orElse("");
		Path existing = LoraProfile.pathFor(adapter);
		LoraProfile prior = null;
		if (Files.exists(existing)) {
			prior = LoraProfile.read(existing);
			if (!prior.encoderId().equals(encoder.modelId()))
				throw new IllegalArgumentException(existing + " was made with " + prior.encoderId() + ", not "
						+ encoder.modelId() + ": profiles of different models do not merge; pass --profile-model "
						+ prior.encoderId() + ", or train into a new --lora-path");
		}
		return new LoraProfiler(encoder, name, prefix, options, adapter, prior);
	}

	public String encoderId() {
		return encoder.modelId();
	}

	public LoraProfileOptions options() {
		return options;
	}

	/** Whether the adapter had a profile on disk when the profiler opened (and not reset since). */
	public boolean hasPriorProfile() {
		return prior != null;
	}

	/** Raw training text as examples: its paragraphs, or its lines when it has no blank line. */
	public static List<String> textExamples(String text) {
		String t = text.replace("\r\n", "\n");
		String[] parts = t.split("\\n\\s*\\n");
		if (parts.length < 2)
			parts = t.split("\\n");
		List<String> out = new ArrayList<>();
		for (String p : parts)
			if (!p.isBlank())
				out.add(p.strip());
		return out;
	}

	/**
	 * Embeds {@code examples}; for two or more, builds the dataset report and writes it beside the adapter.
	 * Nothing is added to the profile until {@link #trained}.
	 */
	public Batch before(List<String> examples) throws IOException {
		List<float[]> vectors = new ArrayList<>(examples.size());
		for (String e : examples)
			vectors.add(embed(e));
		LoraDatasetReport report = null;
		if (examples.size() >= 2) {
			report = LoraDatasetReport.of(encoder.modelId(), examples, vectors, options);
			report.write(LoraDatasetReport.pathFor(adapter));
		}
		return new Batch(List.copyOf(examples), vectors, report);
	}

	/** The batch was trained: its examples count in the profile. */
	public void trained(Batch batch) {
		session.addAll(batch.vectors());
	}

	/** The profile of everything trained (null when nothing was). */
	public LoraProfile profile() {
		LoraProfile now = session.isEmpty() ? null : LoraProfile.of(encoder.modelId(), encoderFile, prefix, session);
		if (prior == null)
			return now;
		return now == null ? prior : prior.merge(now);
	}

	/** Writes {@code <adapter>.profile.json}; returns its path, or null when nothing was trained. */
	public Path writeProfile() throws IOException {
		LoraProfile p = profile();
		if (p == null)
			return null;
		Path f = LoraProfile.pathFor(adapter);
		p.write(f);
		return f;
	}

	/** The adapter was reset: forget the examples, the prior profile included. */
	public void reset() {
		prior = null;
		session.clear();
	}

	/** The unit vector of one example with the prefix; split into pieces when longer than the context. */
	float[] embed(String example) {
		String text = prefix + example;
		int limit = encoder.encoder().config().contextLength();
		if (encoder.tokenize(text).length <= limit)
			return encoder.embed(text);
		double[] sum = null;
		for (String piece : pieces(example, limit - encoder.tokenize(prefix).length)) {
			float[] v = encoder.embed(prefix + piece);
			if (sum == null)
				sum = new double[v.length];
			for (int i = 0; i < v.length; i++)
				sum[i] += v[i];
		}
		return LoraProfile.unit(sum);
	}

	/** Word runs whose tokens, specials included, fit {@code limit}; a single over-long word is split by chars. */
	private List<String> pieces(String text, int limit) {
		List<String> out = new ArrayList<>();
		StringBuilder cur = new StringBuilder();
		int curTokens = 0;
		for (String word : text.strip().split("\\s+")) {
			int t = encoder.tokenize(word).length - 2; // without [CLS] and [SEP]
			if (t > limit - 2) {
				if (cur.length() > 0) {
					out.add(cur.toString());
					cur.setLength(0);
					curTokens = 0;
				}
				int step = Math.max(1, word.length() * (limit - 2) / t);
				for (int i = 0; i < word.length(); i += step)
					out.add(word.substring(i, Math.min(word.length(), i + step)));
				continue;
			}
			if (curTokens + t > limit - 2 && cur.length() > 0) {
				out.add(cur.toString());
				cur.setLength(0);
				curTokens = 0;
			}
			if (cur.length() > 0)
				cur.append(' ');
			cur.append(word);
			curTokens += t;
		}
		if (cur.length() > 0)
			out.add(cur.toString());
		return out;
	}
}
