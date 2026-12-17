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
import java.io.PrintStream;
import java.net.http.HttpClient;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.function.Function;

import cab.ml.juno.player.HfGgufFetcher;

/**
 * A model directory and the list of models it serves: finds a supported model there, verifies it by SHA-256 and
 * downloads it from its repository when it is missing or does not match. The directory is
 * {@code ~/.cache/juno/models}, or {@code -Djuno.models.dir}, or {@code JUNO_MODELS_DIR}
 * ({@link HfGgufFetcher#defaultCacheDir()}), the same for every list kept there. Its {@code verified.json}
 * ({@link VerifiedModels}) lists every supported model with its SHA-256 and checkout URL and remembers each hashed
 * file by path, size and modification time, so a file is hashed once.
 *
 * <pre>{@code
 * ModelStore store = ModelStore.open();                       // Juno's list: TinyLlama, moondream2
 * Path tiny = store.ensureDefault(System.out);                // verified, downloaded when missing
 * Path vision = store.ensure(store.catalog().byId("moondream2"), System.out);
 * }</pre>
 */
public final class ModelStore {

	private final Path dir;
	private final List<Path> readOnlyDirs;
	private final ModelCatalog catalog;
	private final Function<ModelRepository, HfGgufFetcher> fetchers;
	private VerifiedModels verified;

	/**
	 * @param dir          where models are downloaded to, and its {@code verified.json}
	 * @param readOnlyDirs looked in before {@code dir} for a file of the right name and size; never written
	 */
	public ModelStore(Path dir, List<Path> readOnlyDirs, ModelCatalog catalog,
			Function<ModelRepository, HfGgufFetcher> fetchers) throws IOException {
		this.dir = dir.toAbsolutePath().normalize();
		this.readOnlyDirs = List.copyOf(readOnlyDirs);
		this.catalog = catalog;
		this.fetchers = fetchers;
		this.verified = VerifiedModels.read(this.dir);
	}

	public ModelStore(Path dir, ModelCatalog catalog, Function<ModelRepository, HfGgufFetcher> fetchers)
			throws IOException {
		this(dir, List.of(), catalog, fetchers);
	}

	/** Juno's own list in the default directory, downloading over HTTPS. */
	public static ModelStore open() throws IOException {
		return open(ModelCatalog.bundled());
	}

	/** {@code catalog} in the default directory, downloading over HTTPS. */
	public static ModelStore open(ModelCatalog catalog) throws IOException {
		Path dir = defaultDir();
		return new ModelStore(dir, catalog, hubFetchers(dir));
	}

	/** {@code -Djuno.models.dir}, else {@code JUNO_MODELS_DIR}, else {@code ~/.cache/juno/models}. */
	public static Path defaultDir() {
		return HfGgufFetcher.defaultCacheDir();
	}

	/** A Hugging Face Hub client per repository, rooted at the repository's URL, following the CDN redirect. */
	public static Function<ModelRepository, HfGgufFetcher> hubFetchers(Path dir) {
		HttpClient http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build();
		return r -> new HfGgufFetcher(http, r.url(), dir);
	}

	public Path dir() {
		return dir;
	}

	public ModelCatalog catalog() {
		return catalog;
	}

	/** The first file of the right name and size, read-only directories first, or {@code null}; nothing is written. */
	public Path present(SupportedModel m) {
		return present(m, m.file());
	}

	/** {@link #present(SupportedModel)} of a file saved as {@code local}. */
	private Path present(SupportedModel m, String local) {
		List<Path> dirs = new ArrayList<>(readOnlyDirs);
		dirs.add(dir);
		for (Path d : dirs) {
			Path p = d.resolve(local);
			try {
				if (Files.isRegularFile(p) && Files.size(p) == m.bytes())
					return p;
			} catch (IOException ignored) {
				// unreadable: not present
			}
		}
		return null;
	}

	/** Whether {@code m}'s present file is recorded in {@code verified.json} with the list's SHA-256; nothing is hashed. */
	public synchronized boolean verified(SupportedModel m) {
		return verified(m, m.file()) && (m.companion() == null || verified(m.companionModel(), m.companionFile()));
	}

	private boolean verified(SupportedModel m, String local) {
		Path p = present(m, local);
		if (p == null)
			return false;
		try {
			VerifiedModels.Verified v = verified.files().get(p.toAbsolutePath().normalize().toString());
			return v != null && v.size() == Files.size(p)
					&& v.modifiedMillis() == Files.getLastModifiedTime(p).toMillis() && v.sha256().equals(m.sha256());
		} catch (IOException e) {
			return false;
		}
	}

	/** A verified copy of the list's default model. */
	public Path ensureDefault(PrintStream out) throws IOException, InterruptedException {
		return ensure(catalog.defaultModelEntry(), out);
	}

	/**
	 * A verified copy of {@code m}: the present file when its SHA-256 matches, otherwise a fresh download from the
	 * model's repository into the directory, which must match too. While it downloads, a line every five seconds
	 * reports the bytes received.
	 *
	 * @throws IOException when the download fails or its SHA-256 differs from the list's
	 */
	public Path ensure(SupportedModel m, PrintStream out) throws IOException, InterruptedException {
		synchronized (this) {
			VerifiedModels listed = verified.withCatalog(catalog);
			if (!listed.equals(verified)) {
				verified = listed;
				verified.write(dir);
			}
		}
		Path main = ensure(m, m.file(), out);
		if (m.companion() != null) // the published weights the GGUF lacks, beside it
			ensure(m.companionModel(), m.companionFile(), out);
		return main;
	}

	/** {@code m}'s repository file, verified, saved in the directory as {@code local}. */
	private Path ensure(SupportedModel m, String local, PrintStream out) throws IOException, InterruptedException {
		Path p = present(m, local);
		if (p != null) {
			if (hashMatches(p, m, out))
				return p;
			out.println(m.file() + " at " + p + " does not match the list's SHA-256; downloading it again.");
		}
		Files.createDirectories(dir);
		String url = catalog.checkout(m);
		out.println("Downloading " + m.title() + " (" + (m.bytes() >> 20) + " MiB) from " + url);
		Path part = dir.resolve(m.file() + ".part");
		Thread ticker = Thread.ofPlatform().daemon().start(() -> {
			try {
				while (true) {
					Thread.sleep(5000);
					long have = Files.exists(part) ? Files.size(part) : 0;
					out.printf("  %s: %d of %d MiB%n", m.file(), have >> 20, m.bytes() >> 20);
				}
			} catch (InterruptedException | IOException ignored) {
				// download finished or the part file went away
			}
		});
		Path got;
		try {
			got = fetchers.apply(catalog.repository(m.repository())).downloadPinned(m.repo(), m.revision(), m.file(),
					dir);
		} finally {
			ticker.interrupt();
		}
		if (!local.equals(m.file())) // a companion: every repository names it model.safetensors
			got = Files.move(got, dir.resolve(local), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
		if (!hashMatches(got, m, out)) {
			Files.deleteIfExists(got);
			throw new IOException("downloaded " + m.file() + " does not match the list's SHA-256");
		}
		return got;
	}

	/**
	 * Deletes {@code m}'s file from the directory and forgets its hash; a file in a read-only directory stays.
	 *
	 * @return whether a file was deleted
	 */
	public synchronized boolean remove(SupportedModel m) throws IOException {
		if (m.companion() != null)
			remove(m.companionFile());
		return remove(m.file());
	}

	private boolean remove(String local) throws IOException {
		Path p = dir.resolve(local);
		boolean deleted = Files.deleteIfExists(p);
		Files.deleteIfExists(dir.resolve(local + ".part"));
		if (verified.files().remove(p.toAbsolutePath().normalize().toString()) != null || deleted)
			verified.write(dir);
		return deleted;
	}

	private boolean hashMatches(Path p, SupportedModel m, PrintStream out) throws IOException {
		String key = p.toAbsolutePath().normalize().toString();
		long size = Files.size(p);
		long mtime = Files.getLastModifiedTime(p).toMillis();
		VerifiedModels.Verified v;
		synchronized (this) {
			v = verified.files().get(key);
		}
		if (v == null || v.size() != size || v.modifiedMillis() != mtime) {
			out.println("Verifying " + m.file() + " (" + (size >> 20) + " MiB)");
			v = new VerifiedModels.Verified(size, mtime, sha256(p));
			synchronized (this) {
				verified.files().put(key, v);
				verified.write(dir);
			}
		}
		return v.sha256().equals(m.sha256());
	}

	/** The SHA-256 of {@code p}, lower-case hex. */
	public static String sha256(Path p) throws IOException {
		try (InputStream in = Files.newInputStream(p)) {
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			byte[] buf = new byte[1 << 20];
			int n;
			while ((n = in.read(buf)) > 0)
				md.update(buf, 0, n);
			return HexFormat.of().formatHex(md.digest());
		} catch (NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}
}
