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

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import javax.xml.parsers.DocumentBuilderFactory;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.retrieval.Mode;

@DisplayName("HtmlReport: one self-contained, well-formed file")
class HtmlReportTest {

	@Test
	void wellFormedEscapedSelfContained(@TempDir Path dir) throws Exception {
		List<Question> qs = List.of(new Question("Is <b> & \"quoted\" escaped?", List.of("kv.md"), "cache"));
		Report r = Evaluation.builder(EvaluationTest.STUB, EvaluationTest.CORPUS).title("Tiny & <test>").set("prose", qs)
				.arm(Mode.VECTOR, false).arm(Mode.HYBRID, false).note("corpus", "3 passages").build().run();
		Path file = dir.resolve("report.html");
		HtmlReport.write(r, file);
		String html = Files.readString(file);
		DocumentBuilderFactory f = DocumentBuilderFactory.newInstance();
		f.newDocumentBuilder().parse(new ByteArrayInputStream(html.getBytes(StandardCharsets.UTF_8)));
		assertThat(html).contains("VECTOR", "HYBRID", "prose", "3 passages", "stub");
		assertThat(html).contains("Is &lt;b&gt; &amp; &quot;quoted&quot; escaped?", "Tiny &amp; &lt;test&gt;");
		// the XHTML namespace names a URI and loads nothing; anything that would fetch is refused
		assertThat(html).doesNotContain("<script", "src=", "href=", "@import", "url(");
	}
}
