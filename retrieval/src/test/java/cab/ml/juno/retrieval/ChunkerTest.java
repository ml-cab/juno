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
package cab.ml.juno.retrieval;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Chunker: Markdown sections and text paragraphs become passages")
class ChunkerTest {

	@Test
	@DisplayName("a Markdown file: one passage per ## section, id file#slug, the section heading kept in the text")
	void markdownSections() {
		List<Passage> c = Chunker.chunks("leave.md", """
				# Leave
				## Annual leave
				Every employee receives 27 days.
				## Sick days, short and long
				Up to three days need no certificate.
				""");
		assertThat(c).extracting(Passage::id).containsExactly("leave.md#annual-leave",
				"leave.md#sick-days-short-and-long");
		assertThat(c.get(0).text()).isEqualTo("Annual leave. Every employee receives 27 days.");
		assertThat(c.get(0).source()).isEqualTo("leave.md");
	}

	@Test
	@DisplayName("the word limit can be chosen, for models that read fewer tokens")
	void chosenLimit() {
		String body = "word ".repeat(25).strip();
		List<Passage> c = Chunker.chunks("a.md", "## Small\n" + body + "\n", 10);
		assertThat(c).extracting(Passage::id).containsExactly("a.md#small", "a.md#small-2", "a.md#small-3");
	}

	@Test
	@DisplayName("two sections with the same heading get distinct ids: the second and later carry _2, _3, ...")
	void repeatedHeadings() {
		List<Passage> c = Chunker.chunks("notes.md", """
				## What shipped
				One.
				## What shipped
				Two.
				## What shipped
				Three.
				""");
		assertThat(c).extracting(Passage::id).containsExactly("notes.md#what-shipped", "notes.md#what-shipped_2",
				"notes.md#what-shipped_3");
	}

	@Test
	@DisplayName("text before the first ## section is kept, under the # title; label lines such as (ch-1-1)= are dropped")
	void preamble() {
		List<Passage> c = Chunker.chunks("req.md", """
				(ch-1-1)=
				# 1.1. Requirements

				- JDK 25+
				- Maven 3.8+

				## Build
				Run the build.
				""");
		assertThat(c).extracting(Passage::id).containsExactly("req.md#1-1-requirements", "req.md#build");
		assertThat(c.get(0).text()).isEqualTo("1.1. Requirements. - JDK 25+ - Maven 3.8+");
	}

	@Test
	@DisplayName("a text file, or Markdown without ## sections: one passage per paragraph, id file#n")
	void paragraphs() {
		List<Passage> c = Chunker.chunks("notes.txt", "First paragraph\nstill first.\n\nSecond one.\n");
		assertThat(c).extracting(Passage::id).containsExactly("notes.txt#1", "notes.txt#2");
		assertThat(c.get(0).text()).isEqualTo("First paragraph still first.");
	}

	@Test
	@DisplayName("a section longer than the word limit is split into numbered parts")
	void longSection() {
		String body = "word ".repeat(Chunker.MAX_WORDS * 2 + 10).strip();
		List<Passage> c = Chunker.chunks("a.md", "## Big\n" + body + "\n");
		assertThat(c).extracting(Passage::id).containsExactly("a.md#big", "a.md#big-2", "a.md#big-3");
		assertThat(c).allMatch(x -> x.text().split(" ").length <= Chunker.MAX_WORDS + 1);
	}
}
