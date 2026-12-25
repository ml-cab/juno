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
package cab.ml.juno.retrieval.eval;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.retrieval.Mode;

@DisplayName("ret-eval: command-line flags")
class RetrievalEvalMainTest {

	private static RetrievalEvalMain.Options parse(String... args) {
		return RetrievalEvalMain.parse(args);
	}

	@Test
	void defaults() {
		RetrievalEvalMain.Options o = parse("--docs", "d", "--questions", "q.tsv");
		assertThat(o.docs()).isEqualTo(Path.of("d"));
		assertThat(o.questions()).containsExactly(Path.of("q.tsv"));
		assertThat(o.model()).isEqualTo("all-minilm-l6-v2");
		assertThat(o.reranker()).isNull();
		assertThat(o.modes()).containsExactly(Mode.VECTOR, Mode.KEYWORD, Mode.HYBRID, Mode.AUTO);
		assertThat(o.candidates()).isEqualTo(20);
		assertThat(o.words()).isEqualTo(200);
		assertThat(o.out()).isEqualTo(Path.of("ret-eval"));
		assertThat(o.validateOnly()).isFalse();
		assertThat(o.help()).isFalse();
	}

	@Test
	void everyFlag() {
		RetrievalEvalMain.Options o = parse("--docs", "d", "--questions", "a.tsv", "--questions", "b.tsv", "--model",
				"nomic-embed-text-v1.5", "--reranker", "bge-reranker-base", "--modes", "vector,auto", "--candidates", "10",
				"--words", "150", "--out", "o", "--query-prefix", "q: ", "--document-prefix", "d: ", "--validate");
		assertThat(o.questions()).containsExactly(Path.of("a.tsv"), Path.of("b.tsv"));
		assertThat(o.modes()).containsExactly(Mode.VECTOR, Mode.AUTO);
		assertThat(o.reranker()).isEqualTo("bge-reranker-base");
		assertThat(o.candidates()).isEqualTo(10);
		assertThat(o.words()).isEqualTo(150);
		assertThat(o.queryPrefix()).isEqualTo("q: ");
		assertThat(o.documentPrefix()).isEqualTo("d: ");
		assertThat(o.validateOnly()).isTrue();
	}

	@Test
	void refusals() {
		assertThatThrownBy(() -> parse("--questions", "q.tsv")).hasMessageContaining("--docs");
		assertThatThrownBy(() -> parse("--docs", "d")).hasMessageContaining("--questions");
		assertThatThrownBy(() -> parse("--docs", "d", "--questions", "q", "--modes", "fast")).hasMessageContaining("fast");
		assertThatThrownBy(() -> parse("--docs", "d", "--questions", "q", "--bogus")).hasMessageContaining("--bogus");
		assertThatThrownBy(() -> parse("--docs")).hasMessageContaining("--docs");
		assertThatThrownBy(() -> parse("--docs", "d", "--questions", "q", "--candidates", "0"))
				.hasMessageContaining("--candidates");
	}

	@Test
	void help() {
		assertThat(parse("--help").help()).isTrue();
		assertThat(RetrievalEvalMain.usage()).contains("--docs", "--questions", "--model", "--reranker", "--modes",
				"--candidates", "--words", "--out", "--validate", "--query-prefix", "--document-prefix");
	}

	@Test
	@DisplayName("folders starting with _ or . (build output, version control) are not read")
	void skipsBuildFolders(@TempDir Path dir) throws Exception {
		java.nio.file.Files.writeString(dir.resolve("a.md"), "## One\nThe only real passage.\n");
		java.nio.file.Files.createDirectories(dir.resolve("_build/site"));
		java.nio.file.Files.writeString(dir.resolve("_build/site/a.md"), "## One\nA copy.\n");
		java.nio.file.Files.createDirectories(dir.resolve(".git"));
		java.nio.file.Files.writeString(dir.resolve(".git/x.md"), "## Two\nNot a document.\n");
		RetrievalEvalMain.Corpus c = RetrievalEvalMain.corpus(dir, 200);
		assertThat(c.passages()).extracting(p -> p.id()).containsExactly("a.md#one");
		assertThat(c.files()).isEqualTo(1);
		assertThat(c.skipped()).isEqualTo(2);
	}

	@Test
	void setName() {
		assertThat(RetrievalEvalMain.setName(Path.of("dir/support.tsv"))).isEqualTo("support");
		assertThat(RetrievalEvalMain.setName(Path.of("plain"))).isEqualTo("plain");
		assertThat(List.of()).isEmpty();
	}
}
