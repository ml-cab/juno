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

package cab.ml.juno.health;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;

import io.javalin.Javalin;

/**
 * Serves the Juno icon files ({@code static/} on the classpath) for the HTML
 * pages of the health monitor and the API server, which link them as favicon
 * and show the icon in their header.
 *
 * Files are read once at registration and served from memory with a one-day
 * cache lifetime.
 */
public final class PageIcons {

	private static final String[][] FILES = {
			{ "/juno-icon.svg", "image/svg+xml" },
			{ "/juno-icon-32.png", "image/png" },
			{ "/juno-icon-180.png", "image/png" },
			{ "/favicon.ico", "image/x-icon" } };

	private PageIcons() {
	}

	/** Registers a GET route for each icon file on {@code app}. */
	public static void register(Javalin app) {
		for (String[] file : FILES) {
			byte[] body = load("static" + file[0]);
			String contentType = file[1];
			app.get(file[0], ctx -> ctx.contentType(contentType)
					.header("Cache-Control", "public, max-age=86400")
					.result(body));
		}
	}

	private static byte[] load(String resource) {
		try (InputStream in = PageIcons.class.getClassLoader().getResourceAsStream(resource)) {
			if (in == null) {
				throw new IllegalStateException("Missing classpath resource: " + resource);
			}
			return in.readAllBytes();
		} catch (IOException e) {
			throw new UncheckedIOException("Cannot read classpath resource: " + resource, e);
		}
	}
}
