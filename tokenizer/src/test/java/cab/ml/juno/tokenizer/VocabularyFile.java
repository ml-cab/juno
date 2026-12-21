package cab.ml.juno.tokenizer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import cab.ml.juno.node.GgufReader;

/** Builds a GGUF file that holds a vocabulary and no tensors, for tests on a few hand-written pieces. */
final class VocabularyFile {

	private static final int INT32 = 5, FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9;

	private final ByteArrayOutputStream body = new ByteArrayOutputStream();
	private long keys;

	VocabularyFile string(String key, String value) {
		key(key, STRING);
		text(value);
		return this;
	}

	VocabularyFile flag(String key, boolean value) {
		key(key, BOOL);
		body.write(value ? 1 : 0);
		return this;
	}

	VocabularyFile strings(String key, String... values) {
		array(key, STRING, values.length);
		for (String v : values)
			text(v);
		return this;
	}

	VocabularyFile floats(String key, float... values) {
		array(key, FLOAT32, values.length);
		for (float v : values)
			bytes(little(4).putFloat(v));
		return this;
	}

	VocabularyFile ints(String key, int... values) {
		array(key, INT32, values.length);
		for (int v : values)
			bytes(little(4).putInt(v));
		return this;
	}

	GgufTokenizer load(Path dir) throws IOException {
		try (GgufReader r = open(dir)) {
			return GgufTokenizer.load(r);
		}
	}

	GgufReader open(Path dir) throws IOException {
		Path file = Files.createTempFile(dir, "vocabulary", ".gguf");
		ByteArrayOutputStream out = new ByteArrayOutputStream();
		out.write("GGUF".getBytes(StandardCharsets.US_ASCII));
		out.write(little(20).putInt(3).putLong(0).putLong(keys).array());
		body.writeTo(out);
		Files.write(file, out.toByteArray());
		return GgufReader.open(file);
	}

	private void array(String key, int element, int length) {
		key(key, ARRAY);
		bytes(little(12).putInt(element).putLong(length));
	}

	private void key(String key, int type) {
		text(key);
		bytes(little(4).putInt(type));
		keys++;
	}

	private void text(String s) {
		byte[] b = s.getBytes(StandardCharsets.UTF_8);
		bytes(little(8).putLong(b.length));
		body.writeBytes(b);
	}

	private void bytes(ByteBuffer b) {
		body.writeBytes(b.array());
	}

	private static ByteBuffer little(int size) {
		return ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
	}
}
