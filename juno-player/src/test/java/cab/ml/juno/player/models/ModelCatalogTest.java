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
	void junosOwnListIsTinyLlamaByDefaultMoondream2ThreeEmbeddingModelsAndTenRerankers() {
		assertThat(C.models()).extracting(SupportedModel::file).containsExactly("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
				"moondream2-q5_k.llamafile", "nomic-embed-text-v1.5.Q8_0.gguf", "bge-small-en-v1.5-q8_0.gguf",
				"all-MiniLM-L6-v2-Q8_0.gguf", "bge-reranker-base-Q8_0.gguf", "bge-reranker-v2-m3-Q8_0.gguf",
				"jina-reranker-v2-base-multilingual-Q8_0.gguf", "qwen3-reranker-0.6b-q8_0.gguf",
				"gte-multilingual-reranker-base-Q8_0.gguf", "gte-reranker-modernbert-base-Q8_0.gguf",
				"ggml-model-f16.gguf", "Jina-Bert-Implementation-38M-F16.gguf",
				"ms-marco-MiniLM-L6-v2-Q8_0.gguf", "ms-marco-MiniLM-L12-v2.Q8_0.gguf");
		assertThat(C.models().stream().filter(m -> m.capability().equals("rerank")).map(SupportedModel::heap))
				.containsExactly("2g", "3g", "2g", "3g", "2g", "2g", "2g", "2g", "1g", "1g");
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

	@Test
	void everyEntryHasACapabilityAndEmbeddingEntriesTheirPoolingSizesAndPrefixes() {
		assertThat(C.byId("tinyllama-1.1b").capability()).isEqualTo("chat");
		assertThat(C.byId("moondream2").capability()).isEqualTo("vision");
		SupportedModel nomic = C.byId("nomic-embed-text-v1.5");
		assertThat(nomic.capability()).isEqualTo("embedding");
		assertThat(nomic.pooling()).isEqualTo("mean");
		assertThat(nomic.dimensions()).containsExactly(768, 512, 256, 128, 64);
		assertThat(nomic.queryPrefix()).isEqualTo("search_query: ");
		assertThat(nomic.documentPrefix()).isEqualTo("search_document: ");
		SupportedModel bge = C.byId("bge-small-en-v1.5");
		assertThat(bge.pooling()).isEqualTo("cls");
		assertThat(bge.dimensions()).isEmpty();
		assertThat(bge.queryPrefix()).isEqualTo("Represent this sentence for searching relevant passages: ");
		assertThat(bge.documentPrefix()).isNull();
		SupportedModel minilm = C.byId("all-minilm-l6-v2");
		assertThat(minilm.pooling()).isEqualTo("mean");
		assertThat(minilm.queryPrefix()).isNull();
	}

	@Test
	void anEntryIsFoundByItsFileName() {
		assertThat(C.byFile("bge-small-en-v1.5-q8_0.gguf")).map(SupportedModel::id).contains("bge-small-en-v1.5");
		assertThat(C.byFile("other.gguf")).isEmpty();
	}

	@Test
	void anEntryWithoutCapabilityIsAChatModel() {
		assertThat(new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "0".repeat(64)).capability())
				.isEqualTo("chat");
	}

	@Test
	void anUnknownCapabilityAndMisplacedEmbeddingFieldsAreRejected() {
		String sha = "0".repeat(64);
		assertThatThrownBy(() -> new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, sha, null, "audio", null,
				null, null, null)).hasMessageContaining("capability audio");
		assertThat(new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, sha, null, "rerank", null, null, null,
				null).capability()).isEqualTo("rerank");
		assertThatThrownBy(() -> new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, sha, null, "rerank", "cls",
				null, null, null)).hasMessageContaining("pooling");
		assertThatThrownBy(() -> new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, sha, null, "embedding",
				null, null, null, null)).hasMessageContaining("pooling");
		assertThatThrownBy(() -> new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, sha, null, "chat", null,
				List.of(64), null, null)).hasMessageContaining("dimensions");
	}

	private static ModelRepository hf() {
		return new ModelRepository("HF", "Hugging Face", "https://huggingface.co");
	}
}
