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
import java.util.List;

import cab.ml.juno.coordinator.EmbeddingVectors;
import cab.ml.juno.coordinator.EncoderApiServer;
import cab.ml.juno.coordinator.EncoderEmbeddingsHandler;
import cab.ml.juno.node.EmbeddingPooling;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.TextEncoder;
import cab.ml.juno.node.TextEncoders;
import cab.ml.juno.tokenizer.WordPieceTokenizer;

/**
 * A loaded dedicated embedding model: its encoder, its WordPiece tokenizer, the id it is served under and the
 * truncation sizes it publishes. One place for the console, the REST server and {@link JunoPlayer}.
 */
public final class EncoderModel {

	private final String modelId;
	private final TextEncoder encoder;
	private final WordPieceTokenizer tokenizer;
	private final List<Integer> dimensions;

	private EncoderModel(String modelId, TextEncoder encoder, WordPieceTokenizer tokenizer, List<Integer> dimensions) {
		this.modelId = modelId;
		this.encoder = encoder;
		this.tokenizer = tokenizer;
		this.dimensions = List.copyOf(dimensions);
	}

	/**
	 * @param modelId    the id requests and responses use
	 * @param dimensions truncation sizes the model publishes (from the model store; empty for none)
	 * @throws cab.ml.juno.node.UnsupportedModelException when the file is not a supported encoder
	 */
	public static EncoderModel load(Path file, String modelId, List<Integer> dimensions) throws IOException {
		TextEncoder encoder = TextEncoders.load(file);
		WordPieceTokenizer tokenizer;
		try (GgufReader r = GgufReader.open(file)) {
			tokenizer = WordPieceTokenizer.load(r);
		}
		return new EncoderModel(modelId, encoder, tokenizer, dimensions);
	}

	/**
	 * Loads {@code file} under the id and truncation sizes of its entry in Juno's model list (matched by file
	 * name), or under {@link #idFromFile} with no sizes when the list does not have it.
	 */
	public static EncoderModel load(Path file) throws IOException {
		var entry = cab.ml.juno.player.models.ModelCatalog.bundled().byFile(file.getFileName().toString())
				.filter(m -> m.capability().equals("embedding"));
		return load(file, entry.map(m -> m.id()).orElse(idFromFile(file)),
				entry.map(m -> m.dimensions()).orElse(List.of()));
	}

	public String modelId() {
		return modelId;
	}

	public TextEncoder encoder() {
		return encoder;
	}

	public WordPieceTokenizer tokenizer() {
		return tokenizer;
	}

	public List<Integer> dimensions() {
		return dimensions;
	}

	/** Token ids of {@code text}, {@code [CLS]} and {@code [SEP]} included. */
	public int[] tokenize(String text) {
		return tokenizer.encode(text);
	}

	/**
	 * The unit-length embedding of {@code text} with the model's own pooling, as {@code POST /v1/embeddings}
	 * returns it by default.
	 *
	 * @throws IllegalArgumentException when the text is longer than the model's context (it is never truncated)
	 */
	public float[] embed(String text) {
		int[] ids = tokenize(text);
		int limit = encoder.config().contextLength();
		if (ids.length > limit)
			throw new IllegalArgumentException("The text has " + ids.length + " tokens; " + modelId + " reads at most "
					+ limit + " tokens per input (special tokens included)");
		return EmbeddingVectors.normalize(EmbeddingPooling.pool(encoder.encode(ids), encoder.config().pooling()));
	}

	/** A REST server for this model; add routes, then start it. */
	public EncoderApiServer apiServer() {
		return new EncoderApiServer(new EncoderEmbeddingsHandler(encoder, tokenizer, modelId, dimensions));
	}

	/**
	 * The id a file is served under when the model store does not list it: the file name without
	 * {@code .gguf}, lower-cased.
	 */
	static String idFromFile(Path file) {
		String name = file.getFileName().toString();
		if (name.toLowerCase().endsWith(".gguf"))
			name = name.substring(0, name.length() - 5);
		return name.toLowerCase();
	}
}
