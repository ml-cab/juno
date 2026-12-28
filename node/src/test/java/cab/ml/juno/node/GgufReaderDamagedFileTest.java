package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.Consumer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** A length or count the file cannot hold is refused by name, before memory is reserved for it. */
class GgufReaderDamagedFileTest {

	private static final int UINT8 = 0;
	private static final int UINT32 = 4;
	private static final int ARRAY = 9;
	private static final int F32 = 0;

	@TempDir
	Path dir;

	@ParameterizedTest
	@ValueSource(longs = { -1L, 41L, 2_000_000_000L, 1L << 32, Long.MAX_VALUE, Long.MIN_VALUE })
	void stringLength(long length) throws IOException {
		refused(file(0, 1, b -> b.putLong(length).put(new byte[32])));
	}

	@ParameterizedTest
	@ValueSource(longs = { -1L, 1_000L, 2_000_000_000L, 1L << 32, Long.MAX_VALUE })
	void arrayCount(long count) throws IOException {
		refused(file(0, 1, b -> string(b, "k").putInt(ARRAY).putInt(UINT32).putLong(count).putInt(7)));
	}

	@ParameterizedTest
	@ValueSource(longs = { -1L, 1_000_000L, Long.MAX_VALUE })
	void metadataAndTensorCounts(long count) throws IOException {
		refused(file(0, count, b -> string(b, "k").putInt(UINT8).put((byte) 1)));
		refused(file(count, 0, b -> {
		}));
	}

	@ParameterizedTest
	@ValueSource(ints = { -1, 5, Integer.MAX_VALUE })
	void tensorDimensions(int ndims) throws IOException {
		refused(file(1, 0, b -> string(b, "t").putInt(ndims).put(new byte[64])));
	}

	@Test
	void tensorSizeThatOverflowsOrIsNegative() throws IOException {
		refused(file(1, 0, b -> string(b, "t").putInt(2).putLong(1L << 40).putLong(1L << 40).putInt(F32).putLong(0)));
		refused(file(1, 0, b -> string(b, "t").putInt(1).putLong(-4).putInt(F32).putLong(0)));
	}

	@Test
	void headerCutShort() throws IOException {
		Path whole = file(0, 1, b -> string(b, "key").putInt(UINT32).putInt(7));
		byte[] bytes = Files.readAllBytes(whole);
		for (int n = 4; n < bytes.length; n++)
			refused(Files.write(dir.resolve("cut.gguf"), java.util.Arrays.copyOf(bytes, n)));
	}

	@ParameterizedTest
	@ValueSource(booleans = { true, false })
	void weightsCutShort_openForTheHeaderButRefuseTheTensor(boolean mapped) throws IOException {
		Path f = file(1, 0, b -> string(b, "t").putInt(1).putLong(1024).putInt(F32).putLong(0).put(new byte[128]));
		try (GgufReader r = GgufReader.open(f, mapped)) {
			assertThatThrownBy(() -> r.tensorRaw("t")).isInstanceOf(UnsupportedModelException.class)
					.hasMessageContaining(f.getFileName().toString()).hasMessageContaining("4096 bytes");
			assertThatThrownBy(() -> r.tensor("t")).isInstanceOf(UnsupportedModelException.class);
		}
	}

	@Test
	void soundFileStillOpens() throws IOException {
		Path f = file(0, 1, b -> string(b, "k").putInt(ARRAY).putInt(UINT32).putLong(2).putInt(7).putInt(8));
		try (GgufReader r = GgufReader.open(f)) {
			assertThat((Object[]) r.meta("k")).containsExactly(7, 8);
		}
	}

	private static void refused(Path f) {
		assertThatThrownBy(() -> GgufReader.open(f).close()).isInstanceOf(UnsupportedModelException.class)
				.hasMessageStartingWith(f.getFileName() + " is damaged or incomplete: ");
	}

	private Path file(long tensors, long keys, Consumer<ByteBuffer> rest) throws IOException {
		ByteBuffer b = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN);
		b.putInt(0x46554747).putInt(3).putLong(tensors).putLong(keys);
		rest.accept(b);
		return Files.write(dir.resolve("model.gguf"), java.util.Arrays.copyOf(b.array(), b.position()));
	}

	private static ByteBuffer string(ByteBuffer b, String s) {
		byte[] utf8 = s.getBytes(StandardCharsets.UTF_8);
		return b.putLong(utf8.length).put(utf8);
	}
}
