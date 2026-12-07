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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.junit.jupiter.api.Test;

class ModelCatalogTest {

	private static final ModelCatalog C = ModelCatalog.bundled();

	@Test
	void junosOwnListIsTinyLlamaByDefaultAndMoondream2() {
		assertThat(C.models()).extracting(SupportedModel::file).containsExactly("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
				"moondream2-q5_k.llamafile");
		assertThat(C.defaultModelEntry().id()).isEqualTo("tinyllama-1.1b");
		assertThat(C.defaultRepository()).isEqualTo("HF");
		assertThat(C.repository("HF").url()).isEqualTo("https://huggingface.co");
	}

	@Test
	void everyModelHasAPinnedHubCheckout() {
		for (SupportedModel m : C.models())
			assertThat(C.checkout(m)).as(m.id())
					.matches("https://huggingface\\.co/[\\w.-]+/[\\w.-]+/resolve/[0-9a-f]{40}/[\\w.-]+\\.(gguf|llamafile)")
					.endsWith("/" + m.file());
		assertThat(C.checkout(C.defaultModelEntry())).isEqualTo("https://huggingface.co/TheBloke/"
				+ "TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/52e7645ba7c309695bec7ac98f4f005b139cf465/"
				+ "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
	}

	@Test
	void anotherListIsReadFromItsJsonWithItsHeap() throws Exception {
		String json = """
				{"defaultRepository":"HF","defaultModel":"x",
				 "repositories":[{"id":"HF","title":"Hugging Face","url":"https://huggingface.co/"}],
				 "models":[{"id":"x","title":"X","repository":"HF","repo":"a/b","revision":"abc","file":"x.gguf",
				            "bytes":1,"sha256":"%s","heap":"8g","comment":"unknown fields are ignored"}]}
				""".formatted("0".repeat(64));
		ModelCatalog c = ModelCatalog.read(new ByteArrayInputStream(json.getBytes(StandardCharsets.UTF_8)));
		assertThat(c.byId("x").heap()).isEqualTo("8g");
		assertThat(c.checkout(c.byId("x"))).isEqualTo("https://huggingface.co/a/b/resolve/abc/x.gguf");
		assertThat(c.contains("x")).isTrue();
		assertThat(c.contains("y")).isFalse();
		assertThatThrownBy(() -> c.byId("y")).hasMessageContaining("supported: [x]");
	}

	@Test
	void aModelOfAnUnlistedRepositoryIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "NOPE", "a/b", "abc", "x.gguf", 1, "0".repeat(64));
		assertThatThrownBy(() -> new ModelCatalog("HF", "x", List.of(hf()), List.of(m)))
				.hasMessageContaining("unknown repository NOPE");
	}

	@Test
	void aDefaultModelThatIsNotListedIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "0".repeat(64));
		assertThatThrownBy(() -> new ModelCatalog("HF", "y", List.of(hf()), List.of(m)))
				.hasMessageContaining("default model y");
	}

	@Test
	void aShaThatIsNotSixtyFourHexDigitsIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "abc");
		assertThatThrownBy(() -> new ModelCatalog("HF", "x", List.of(hf()), List.of(m)))
				.hasMessageContaining("sha256");
	}

	private static ModelRepository hf() {
		return new ModelRepository("HF", "Hugging Face", "https://huggingface.co");
	}
}
