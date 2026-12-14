package cab.ml.juno.node;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Writes a small GGUF v3 file with metadata and tensors, independent of the production writer: the source files of
 * the quantize tests. Metadata values: {@link String}, {@link Integer} (uint32), {@link Float} (float32),
 * {@code String[]} and {@code int[]} (int32) arrays. Each tensor's data starts on a 32-byte boundary.
 */
final class SyntheticGguf {

	static final int F32 = 0;
	static final int F16 = 1;
	static final int BF16 = 30;

	private record Tensor(String name, long[] dims, int type, byte[] data) {
	}

	private final ByteArrayOutputStream meta = new ByteArrayOutputStream();
	private int metaCount;
	private final List<Tensor> tensors = new ArrayList<>();

	SyntheticGguf meta(String key, Object value) {
		meta.writeBytes(string(key));
		meta.writeBytes(switch (value) {
		case String s -> concat(le(4).putInt(8).array(), string(s));
		case Integer i -> le(8).putInt(4).putInt(i).array();
		case Float f -> le(8).putInt(6).putFloat(f).array();
		case String[] a -> {
			ByteArrayOutputStream b = new ByteArrayOutputStream();
			b.writeBytes(le(16).putInt(9).putInt(8).putLong(a.length).array());
			for (String s : a)
				b.writeBytes(string(s));
			yield b.toByteArray();
		}
		case int[] a -> {
			ByteBuffer b = le(16 + 4 * a.length).putInt(9).putInt(5).putLong(a.length);
			for (int x : a)
				b.putInt(x);
			yield b.array();
		}
		default -> throw new IllegalArgumentException("unsupported metadata value " + value.getClass());
		});
		metaCount++;
		return this;
	}

	/** A tensor of {@code type} from floats ({@link #F32}, {@link #F16} or {@link #BF16}); {@code dims[0]} is the row. */
	SyntheticGguf tensor(String name, int type, float[] values, long... dims) {
		ByteBuffer b = le(values.length * (type == F32 ? 4 : 2));
		for (float v : values) {
			if (type == F32)
				b.putFloat(v);
			else if (type == F16)
				b.putShort(Float.floatToFloat16(v));
			else
				b.putShort((short) (Float.floatToRawIntBits(v) >>> 16));
		}
		return raw(name, type, b.array(), dims);
	}

	/** A tensor of any type from its encoded bytes. */
	SyntheticGguf raw(String name, int type, byte[] data, long... dims) {
		tensors.add(new Tensor(name, dims, type, data));
		return this;
	}

	Path write(Path file) throws IOException {
		ByteArrayOutputStream out = new ByteArrayOutputStream();
		out.writeBytes(le(24).putInt(0x46554747).putInt(3).putLong(tensors.size()).putLong(metaCount).array());
		out.writeBytes(meta.toByteArray());
		long offset = 0;
		for (Tensor t : tensors) {
			out.writeBytes(string(t.name()));
			ByteBuffer b = le(4 + 8 * t.dims().length + 4 + 8).putInt(t.dims().length);
			for (long d : t.dims())
				b.putLong(d);
			out.writeBytes(b.putInt(t.type()).putLong(offset).array());
			offset = align(offset + t.data().length);
		}
		pad(out);
		for (Tensor t : tensors) {
			out.writeBytes(t.data());
			pad(out);
		}
		Files.write(file, out.toByteArray());
		return file;
	}

	private static void pad(ByteArrayOutputStream out) {
		out.writeBytes(new byte[(int) (align(out.size()) - out.size())]);
	}

	private static long align(long n) {
		return (n + 31) / 32 * 32;
	}

	private static byte[] string(String s) {
		byte[] b = s.getBytes(StandardCharsets.UTF_8);
		return le(8 + b.length).putLong(b.length).put(b).array();
	}

	private static byte[] concat(byte[] a, byte[] b) {
		byte[] c = new byte[a.length + b.length];
		System.arraycopy(a, 0, c, 0, a.length);
		System.arraycopy(b, 0, c, a.length, b.length);
		return c;
	}

	private static ByteBuffer le(int n) {
		return ByteBuffer.allocate(n).order(ByteOrder.LITTLE_ENDIAN);
	}
}
