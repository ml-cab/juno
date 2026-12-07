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
 */
public record SupportedModel(String id, String title, String repository, String repo, String revision, String file,
		long bytes, String sha256, String heap) {

	public SupportedModel(String id, String title, String repository, String repo, String revision, String file,
			long bytes, String sha256) {
		this(id, title, repository, repo, revision, file, bytes, sha256, null);
	}
}
