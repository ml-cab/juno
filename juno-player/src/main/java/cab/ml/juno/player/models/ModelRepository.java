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
 * A place supported models are downloaded from: a Hugging Face Hub. The default repository, {@code HF}, is
 * {@code https://huggingface.co}. A model is checked out of it at {@code <url>/<repo>/resolve/<revision>/<file>}.
 *
 * @param id    short name a {@link SupportedModel} refers to, e.g. {@code HF}
 * @param title human-readable name
 * @param url   base URL, without a trailing slash
 */
public record ModelRepository(String id, String title, String url) {

	public ModelRepository {
		if (id == null || id.isBlank())
			throw new IllegalArgumentException("a model repository needs an id");
		if (url == null || !(url.startsWith("https://") || url.startsWith("http://")))
			throw new IllegalArgumentException("model repository " + id + ": url must be http(s), got " + url);
		url = url.endsWith("/") ? url.substring(0, url.length() - 1) : url;
	}

	/** The download URL of {@code m}'s pinned file in this repository. */
	public String checkout(SupportedModel m) {
		return url + "/" + m.repo() + "/resolve/" + m.revision() + "/" + m.file();
	}
}
