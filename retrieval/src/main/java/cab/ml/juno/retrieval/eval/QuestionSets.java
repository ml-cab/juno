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

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads question sets: one question per line, three tab-separated fields: the question, the accepted sources separated
 * by {@code |}, and the marker. Blank lines are skipped.
 */
public final class QuestionSets {

	private QuestionSets() {
	}

	public static List<Question> readTsv(Path file) {
		try (InputStream in = Files.newInputStream(file)) {
			return readTsv(in, file.getFileName().toString());
		} catch (IOException e) {
			throw new UncheckedIOException(e);
		}
	}

	/** @param name the set's name in error messages */
	public static List<Question> readTsv(InputStream in, String name) {
		String text;
		try {
			text = new String(in.readAllBytes(), StandardCharsets.UTF_8);
		} catch (IOException e) {
			throw new UncheckedIOException(e);
		}
		List<Question> out = new ArrayList<>();
		String[] lines = text.split("\r?\n");
		for (int i = 0; i < lines.length; i++) {
			if (lines[i].isBlank())
				continue;
			String[] f = lines[i].split("\t");
			if (f.length != 3)
				throw new IllegalArgumentException(name + " line " + (i + 1) + ": expected 3 tab-separated fields, got "
						+ f.length);
			out.add(new Question(f[0], List.of(f[1].split("\\|")), f[2]));
		}
		return out;
	}
}
