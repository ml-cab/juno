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

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * A list of supported models, the model repositories they come from, the default repository and the default
 * model, as a {@code models.json} holds them. Juno ships its own list ({@link #bundled()}: TinyLlama 1.1B Chat
 * Q4_K_M, the default, and moondream2); other tools read theirs with {@link #read(InputStream)} or
 * {@link #read(Path)} and keep them in the same model directory ({@link ModelStore}).
 */
public record ModelCatalog(String defaultRepository, String defaultModel, List<ModelRepository> repositories,
		List<SupportedModel> models) {

	/** The resource name of Juno's own list, beside this class. */
	public static final String RESOURCE = "models.json";

	private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");

	public ModelCatalog {
		repositories = List.copyOf(repositories);
		models = List.copyOf(models);
		Set<String> repoIds = new HashSet<>();
		for (ModelRepository r : repositories)
			if (!repoIds.add(r.id()))
				throw new IllegalArgumentException("model repository " + r.id() + " is listed twice");
		if (!repoIds.contains(defaultRepository))
			throw new IllegalArgumentException("default repository " + defaultRepository + " is not listed");
		Set<String> ids = new HashSet<>();
		for (SupportedModel m : models) {
			if (!ids.add(m.id()))
				throw new IllegalArgumentException("model " + m.id() + " is listed twice");
			if (!repoIds.contains(m.repository()))
				throw new IllegalArgumentException("model " + m.id() + ": unknown repository " + m.repository());
			if (m.sha256() == null || !SHA256.matcher(m.sha256()).matches())
				throw new IllegalArgumentException("model " + m.id() + ": sha256 must be 64 lower-case hex digits");
			if (m.bytes() <= 0 || m.revision() == null || m.revision().isBlank())
				throw new IllegalArgumentException("model " + m.id() + ": needs a size and a pinned revision");
		}
		if (!ids.contains(defaultModel))
			throw new IllegalArgumentException("default model " + defaultModel + " is not listed");
	}

	/** Juno's own list, shipped in this jar. */
	public static ModelCatalog bundled() {
		return Holder.BUNDLED;
	}

	/** A list in the {@code models.json} format. */
	public static ModelCatalog read(InputStream in) throws IOException {
		return Json.MAPPER.readValue(in, ModelCatalog.class);
	}

	public static ModelCatalog read(Path file) throws IOException {
		try (InputStream in = Files.newInputStream(file)) {
			return read(in);
		}
	}

	/** The list in the classpath resource {@code name} beside {@code anchor}. */
	public static ModelCatalog resource(Class<?> anchor, String name) {
		try (InputStream in = anchor.getResourceAsStream(name)) {
			if (in == null)
				throw new IllegalStateException(name + " is missing from the classpath beside " + anchor.getName());
			return read(in);
		} catch (IOException e) {
			throw new UncheckedIOException("cannot read " + name, e);
		}
	}

	/** @throws IllegalArgumentException naming the supported ids when {@code id} is not one of them */
	public SupportedModel byId(String id) {
		for (SupportedModel m : models)
			if (m.id().equals(id))
				return m;
		throw new IllegalArgumentException("no supported model " + id + "; supported: "
				+ models.stream().map(SupportedModel::id).toList());
	}

	/** The entry whose file is named {@code fileName}, if the list has one. */
	public java.util.Optional<SupportedModel> byFile(String fileName) {
		return models.stream().filter(m -> m.file().equals(fileName)).findFirst();
	}

	public boolean contains(String id) {
		return models.stream().anyMatch(m -> m.id().equals(id));
	}

	public ModelRepository repository(String id) {
		for (ModelRepository r : repositories)
			if (r.id().equals(id))
				return r;
		throw new IllegalArgumentException("no model repository " + id);
	}

	/** The model used when none is named. */
	public SupportedModel defaultModelEntry() {
		return byId(defaultModel);
	}

	/** Where {@code m} is downloaded from: its repository's checkout URL. */
	public String checkout(SupportedModel m) {
		return repository(m.repository()).checkout(m);
	}

	private static final class Holder {
		static final ModelCatalog BUNDLED = resource(ModelCatalog.class, RESOURCE);
	}
}
