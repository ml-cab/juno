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
package cab.ml.juno.tokenizer;

import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.GgufReader;

@DisplayName("Unigram vocabularies go to UnigramTokenizer only")
class GgufTokenizerUnigramRefusalTest {

	@Test
	@DisplayName("GgufTokenizer refuses a t5 vocabulary, UnigramTokenizer refuses any other")
	void t5VocabularyIsRoutedByName(@TempDir Path dir) throws IOException {
		Path t5 = vocabFile(dir, "t5");
		try (GgufReader r = GgufReader.open(t5)) {
			assertThatThrownBy(() -> GgufTokenizer.load(r)).isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining("t5").hasMessageContaining("UnigramTokenizer");
		}
		Path llama = vocabFile(dir, "llama");
		try (GgufReader r = GgufReader.open(llama)) {
			assertThatThrownBy(() -> UnigramTokenizer.load(r)).isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining("'llama'");
		}
	}

	/** A GGUF file with no tensors and one key, {@code tokenizer.ggml.model}. */
	private static Path vocabFile(Path dir, String model) throws IOException {
		Path file = dir.resolve(model + "-vocab.gguf");
		ByteArrayOutputStream out = new ByteArrayOutputStream();
		out.write("GGUF".getBytes(StandardCharsets.US_ASCII));
		out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(3).array());
		out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(0).array());
		out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(1).array());
		writeString(out, "tokenizer.ggml.model");
		out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(8).array());
		writeString(out, model);
		Files.write(file, out.toByteArray());
		return file;
	}

	private static void writeString(ByteArrayOutputStream out, String s) throws IOException {
		byte[] b = s.getBytes(StandardCharsets.UTF_8);
		out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(b.length).array());
		out.write(b);
	}
}
