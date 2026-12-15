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
package cab.ml.juno.node;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads named tensors of a {@code .safetensors} file (an 8-byte little-endian header length, a JSON header naming each
 * tensor's dtype, shape and byte range, then the data). Only what a GGUF lacks is read from one: a few small tensors
 * (a reranker's pooler), each as floats from {@code F32}, {@code F16} or {@code BF16}. The header is parsed by a strict
 * reader of the JSON subset the format uses; anything else is refused naming the file.
 */
public final class SafeTensorsFile {

	/** One tensor's header entry. */
	public record Entry(String dtype, long[] shape, long begin, long end) {
		long elements() {
			long n = 1;
			for (long d : shape)
				n *= d;
			return n;
		}
	}

	private final Path path;
	private final long dataStart;
	private final Map<String, Entry> entries;

	private SafeTensorsFile(Path path, long dataStart, Map<String, Entry> entries) {
		this.path = path;
		this.dataStart = dataStart;
		this.entries = entries;
	}

	/** @throws IOException naming the file when it cannot be read or its header is not a safetensors header */
	public static SafeTensorsFile open(Path path) throws IOException {
		try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
			ByteBuffer len = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
			readFully(ch, len, 0);
			long n = len.flip().getLong();
			if (n <= 0 || n > 100L << 20 || 8 + n > ch.size())
				throw new IOException(path + ": not a safetensors file (header length " + n + ")");
			ByteBuffer head = ByteBuffer.allocate((int) n);
			readFully(ch, head, 8);
			String json = new String(head.array(), StandardCharsets.UTF_8);
			Map<String, Entry> entries = new HashMap<>();
			try {
				Object root = new Json(json).value();
				if (!(root instanceof Map<?, ?> m))
					throw new IllegalArgumentException("the header is not an object");
				for (var e : m.entrySet()) {
					String name = (String) e.getKey();
					if (name.equals("__metadata__"))
						continue;
					Map<?, ?> t = (Map<?, ?>) e.getValue();
					List<?> shape = (List<?>) t.get("shape"), off = (List<?>) t.get("data_offsets");
					long[] dims = new long[shape.size()];
					for (int i = 0; i < dims.length; i++)
						dims[i] = ((Number) shape.get(i)).longValue();
					entries.put(name, new Entry((String) t.get("dtype"), dims, ((Number) off.get(0)).longValue(),
							((Number) off.get(1)).longValue()));
				}
			} catch (RuntimeException e) {
				throw new IOException(path + ": unreadable safetensors header: " + e.getMessage(), e);
			}
			return new SafeTensorsFile(path, 8 + n, entries);
		}
	}

	private static void readFully(FileChannel ch, ByteBuffer b, long at) throws IOException {
		while (b.hasRemaining()) {
			int r = ch.read(b, at + b.position());
			if (r < 0)
				throw new IOException("unexpected end of file");
		}
	}

	public boolean has(String name) {
		return entries.containsKey(name);
	}

	/** The tensor's header entry, or {@code null}. */
	public Entry entry(String name) {
		return entries.get(name);
	}

	/**
	 * The tensor as floats, in the file's row-major order.
	 *
	 * @throws IOException naming the tensor when it is missing, its dtype is not F32, F16 or BF16, or its byte range
	 *                     does not match its shape
	 */
	public float[] floats(String name) throws IOException {
		Entry e = entries.get(name);
		if (e == null)
			throw new IOException(path.getFileName() + ": no tensor " + name);
		int width = switch (e.dtype()) {
		case "F32" -> 4;
		case "F16", "BF16" -> 2;
		default -> throw new IOException(path.getFileName() + ": tensor " + name + " has dtype " + e.dtype()
				+ " (F32, F16 or BF16 are read)");
		};
		long count = e.elements();
		if (e.end() - e.begin() != count * width || count > Integer.MAX_VALUE)
			throw new IOException(path.getFileName() + ": tensor " + name + " byte range does not match its shape");
		ByteBuffer b = ByteBuffer.allocate((int) (count * width)).order(ByteOrder.LITTLE_ENDIAN);
		try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
			readFully(ch, b, dataStart + e.begin());
		}
		b.flip();
		float[] out = new float[(int) count];
		for (int i = 0; i < out.length; i++)
			out[i] = switch (e.dtype()) {
			case "F32" -> b.getFloat();
			case "F16" -> Float.float16ToFloat(b.getShort());
			default -> Float.intBitsToFloat((b.getShort() & 0xFFFF) << 16);
			};
		return out;
	}

	/** A strict reader of the JSON a safetensors header holds: objects, arrays, strings, integers, null. */
	private static final class Json {
		private final String s;
		private int i;

		Json(String s) {
			this.s = s;
		}

		Object value() {
			skip();
			char c = s.charAt(i);
			Object v = switch (c) {
			case '{' -> object();
			case '[' -> array();
			case '"' -> string();
			case 'n' -> literal("null", null);
			default -> number();
			};
			skip();
			return v;
		}

		private Map<String, Object> object() {
			Map<String, Object> m = new HashMap<>();
			i++;
			skip();
			if (s.charAt(i) == '}') {
				i++;
				return m;
			}
			while (true) {
				skip();
				String k = string();
				skip();
				expect(':');
				m.put(k, value());
				if (s.charAt(i) == ',') {
					i++;
					continue;
				}
				expect('}');
				return m;
			}
		}

		private List<Object> array() {
			List<Object> a = new ArrayList<>();
			i++;
			skip();
			if (s.charAt(i) == ']') {
				i++;
				return a;
			}
			while (true) {
				a.add(value());
				if (s.charAt(i) == ',') {
					i++;
					continue;
				}
				expect(']');
				return a;
			}
		}

		private String string() {
			expect('"');
			StringBuilder b = new StringBuilder();
			while (s.charAt(i) != '"') {
				char c = s.charAt(i++);
				if (c == '\\') {
					char e = s.charAt(i++);
					switch (e) {
					case 'u' -> {
						b.append((char) Integer.parseInt(s.substring(i, i + 4), 16));
						i += 4;
					}
					case 'n' -> b.append('\n');
					case 't' -> b.append('\t');
					case 'r' -> b.append('\r');
					case 'b' -> b.append('\b');
					case 'f' -> b.append('\f');
					default -> b.append(e);
					}
				} else
					b.append(c);
			}
			i++;
			return b.toString();
		}

		private Object number() {
			int start = i;
			if (s.charAt(i) == '-')
				i++;
			while (i < s.length() && Character.isDigit(s.charAt(i)))
				i++;
			if (start == i)
				throw new IllegalArgumentException("unexpected '" + s.charAt(i) + "' at " + i);
			return Long.parseLong(s.substring(start, i));
		}

		private Object literal(String word, Object v) {
			if (!s.startsWith(word, i))
				throw new IllegalArgumentException("unexpected token at " + i);
			i += word.length();
			return v;
		}

		private void expect(char c) {
			if (s.charAt(i) != c)
				throw new IllegalArgumentException("expected '" + c + "' at " + i);
			i++;
		}

		private void skip() {
			while (i < s.length() && Character.isWhitespace(s.charAt(i)))
				i++;
		}
	}
}
