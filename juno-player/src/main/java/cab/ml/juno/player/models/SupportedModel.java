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
package cab.ml.juno.player.models;

import java.util.List;
import java.util.Set;

/**
 * A model of a {@link ModelCatalog}: one file in a {@link ModelRepository}, pinned to a commit, a size and a
 * SHA-256, so every machine runs on byte-identical weights.
 *
 * @param id         catalog id, e.g. {@code tinyllama-1.1b}
 * @param title      human-readable name
 * @param repository id of the {@link ModelRepository} the file is checked out of
 * @param repo       the repository's model path, e.g. {@code TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF}
 * @param revision   the pinned commit
 * @param file       file name, also its name in the model directory
 * @param bytes      file size
 * @param sha256     SHA-256 of the file, lower-case hex
 * @param heap       a JVM heap that serves the model, e.g. {@code 4g}; {@code null} when the list gives none
 * @param companion  a second pinned file of the same repository kind that the model needs beside its GGUF (the published
 *                   {@code model.safetensors} of a reranker whose GGUF lost its pooler), saved as
 *                   {@link #companionFile()}; {@code null} for none
 */
public record SupportedModel(String id, String title, String repository, String repo, String revision, String file,
		long bytes, String sha256, String heap, String capability, String pooling, List<Integer> dimensions,
		String queryPrefix, String documentPrefix, Companion companion) {

	/** A companion file: {@code repo} at {@code revision}, {@code file} there, its size and SHA-256. */
	public record Companion(String repo, String revision, String file, long bytes, String sha256) {
	}

	public SupportedModel(String id, String title, String repository, String repo, String revision, String file,
			long bytes, String sha256, String heap, String capability, String pooling, List<Integer> dimensions,
			String queryPrefix, String documentPrefix) {
		this(id, title, repository, repo, revision, file, bytes, sha256, heap, capability, pooling, dimensions, queryPrefix,
				documentPrefix, null);
	}

	/** The companion's name in the model directory: {@code <file without .gguf>.safetensors}, where Juno looks for it. */
	public String companionFile() {
		return file.replaceFirst("(?i)\\.gguf$", "") + ".safetensors";
	}

	/** The companion as a model of its own (its repository file and pins), for the store's download. */
	public SupportedModel companionModel() {
		return companion == null ? null
				: new SupportedModel(id, title + ", published weights", repository, companion.repo(), companion.revision(),
						companion.file(), companion.bytes(), companion.sha256(), heap, capability, null, null, null, null);
	}

	/**
	 * What a model does: {@code chat} (the default), {@code vision}, {@code embedding} or {@code rerank} (a
	 * cross-encoder scoring query/document pairs, served by {@code POST /v1/rerank}).
	 */
	public static final Set<String> CAPABILITIES = Set.of("chat", "vision", "embedding", "rerank");

	/**
	 * @throws IllegalArgumentException for an unknown capability, an embedding model without {@code pooling}
	 *                                  ({@code mean} or {@code cls}), or pooling, sizes or prefixes on a model
	 *                                  that is not an embedding model
	 */
	public SupportedModel {
		capability = capability == null ? "chat" : capability;
		dimensions = dimensions == null ? List.of() : List.copyOf(dimensions);
		if (!CAPABILITIES.contains(capability))
			throw new IllegalArgumentException("model " + id + ": capability " + capability + " is not one of " + CAPABILITIES);
		if (capability.equals("embedding")) {
			if (!"mean".equals(pooling) && !"cls".equals(pooling))
				throw new IllegalArgumentException("model " + id + ": an embedding model needs pooling mean or cls");
		} else if (pooling != null || !dimensions.isEmpty() || queryPrefix != null || documentPrefix != null) {
			throw new IllegalArgumentException("model " + id + ": pooling, dimensions and prefixes belong to embedding models only");
		}
	}

	public SupportedModel(String id, String title, String repository, String repo, String revision, String file,
			long bytes, String sha256, String heap) {
		this(id, title, repository, repo, revision, file, bytes, sha256, heap, null, null, null, null, null, null);
	}

	public SupportedModel(String id, String title, String repository, String repo, String revision, String file,
			long bytes, String sha256) {
		this(id, title, repository, repo, revision, file, bytes, sha256, null);
	}
}
