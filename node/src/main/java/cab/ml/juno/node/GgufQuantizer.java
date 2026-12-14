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

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

/**
 * Writes a quantized copy of a GGUF model: the engine of {@code ./juno quantize}.
 *
 * <p>Every tensor of two or more dimensions is encoded to the target format, row by row, from its F32, F16 or BF16
 * weights; a file holding any other type there is refused (requantizing is not supported). Exceptions, each named in
 * the tensor's {@link TensorPlan#note()}:
 * <ul>
 * <li>One-dimensional tensors (norms, biases) and expert routers ({@code *ffn_gate_inp.weight}) keep their type.</li>
 * <li>The output projection ({@code output.weight}, or {@code token_embd.weight} when the model ties it) gets Q6_K
 * when the target has fewer bits per weight.</li>
 * <li>Q2_K writes only the token embedding and the attention query and key matrices in Q2_K, the rest in Q3_K
 * ({@link #q2kTakesQ3K}).</li>
 * <li>A row whose length is not a multiple of the format's block takes the format's {@link GgufQuantTarget#fallback()}
 * when its block fits, otherwise keeps its type.</li>
 * </ul>
 *
 * <p>Metadata is copied entry for entry, except {@code general.file_type} (set to the target's) and
 * {@code general.quantization_version} (set to 2), each added when absent. Tensors keep their order and dimensions;
 * each one's data starts on a 32-byte boundary. The file is written beside the output as {@code <output>.part} and
 * moved into place when complete, so a failed run leaves no partial output; an output that is the source file is
 * refused. The source is read through a read-only mapping, so the heap holds one chunk of rows at a time.
 */
public final class GgufQuantizer {

	private static final int GGUF_MAGIC = 0x46554747;
	private static final int GGUF_VERSION = 3;
	private static final int ALIGNMENT = 32;
	private static final int TYPE_F32 = 0;
	private static final int TYPE_F16 = 1;
	private static final int TYPE_BF16 = 30;
	private static final int KV_UINT32 = 4;
	private static final int QUANTIZATION_VERSION = 2;
	static final String FILE_TYPE_KEY = "general.file_type";
	static final String QUANTIZATION_VERSION_KEY = "general.quantization_version";

	/** Weights encoded per chunk of rows: bounds the heap a tensor needs. */
	private static final long CHUNK_WEIGHTS = 1L << 22;

	private static final ValueLayout.OfFloat F32_LE = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfShort I16_LE = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ThreadLocal<float[]> ROW = ThreadLocal.withInitial(() -> new float[0]);
	private static final ThreadLocal<short[]> HALF_ROW = ThreadLocal.withInitial(() -> new short[0]);

	private GgufQuantizer() {
	}

	/**
	 * What happens to one tensor: {@code format} is the format it is encoded to, {@code null} when its bytes are copied
	 * unchanged; {@code note} says why a tensor is not in the target format, {@code null} when nothing needs saying.
	 */
	public record TensorPlan(String name, long[] dims, int sourceType, GgufQuantTarget format, String note) {

		/** The GGUF type the tensor has in the output. */
		public int outputType() {
			return format == null ? sourceType : format.type;
		}

		long weights() {
			long n = 1;
			for (long d : dims)
				n *= d;
			return n;
		}

		long outputBytes() {
			return format == null ? GgufReader.rawByteCount(sourceType, weights()) : format.encodedBytes(weights());
		}
	}

	/** The output's tensors in file order, and the two file sizes. */
	public record Result(GgufQuantTarget target, List<TensorPlan> tensors, long sourceBytes, long outputBytes) {
	}

	/** Called after each tensor is written, in file order. */
	@FunctionalInterface
	public interface Progress {
		void tensorWritten(int index, int total, TensorPlan tensor);
	}

	/**
	 * Writes {@code source} quantized to {@code target} at {@code output}.
	 *
	 * @throws UnsupportedModelException when no Juno handler reads the source's architecture
	 * @throws IllegalArgumentException  when the output is the source, a weight tensor is already quantized, or the
	 *                                   file's alignment is not 32 bytes
	 */
	public static Result quantize(Path source, GgufQuantTarget target, Path output, Progress progress)
			throws IOException {
		ModelFileGate.requireLoadable(source);
		if (Files.exists(output) && Files.isSameFile(output, source))
			throw new IllegalArgumentException("quantize output " + output
					+ " is the same file as the model; choose a different output path");
		Path part = output.resolveSibling(output.getFileName() + ".part");
		List<TensorPlan> plan;
		try (GgufReader r = GgufReader.open(source, true);
				FileChannel in = FileChannel.open(source, StandardOpenOption.READ)) {
			plan = plan(r, target);
			Metadata meta = metadata(r, in, target);
			try (FileChannel out = FileChannel.open(part, StandardOpenOption.WRITE, StandardOpenOption.CREATE,
					StandardOpenOption.TRUNCATE_EXISTING)) {
				write(r, in, out, plan, meta, progress);
			}
			Files.move(part, output, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
		} catch (IOException | RuntimeException e) {
			Files.deleteIfExists(part);
			throw e;
		}
		return new Result(target, List.copyOf(plan), Files.size(source), Files.size(output));
	}

	/**
	 * What {@link #quantize} does with each tensor of {@code r}, in file order; refuses a file it cannot quantize.
	 * {@code note} is set for an exception to the target's rule (output projection, fallback, kept), not for Q2_K's
	 * Q3_K matrices, which are part of the format.
	 */
	static List<TensorPlan> plan(GgufReader r, GgufQuantTarget target) {
		if (r.meta("general.alignment") instanceof Number a && a.longValue() != ALIGNMENT)
			throw new IllegalArgumentException("general.alignment " + a + " is not supported: quantize reads files"
					+ " aligned to " + ALIGNMENT + " bytes");
		boolean tiedOutput = !r.hasTensor("output.weight");
		List<TensorPlan> plan = new ArrayList<>();
		for (String name : r.tensorOrder()) {
			long[] dims = r.tensorDims(name);
			int src = r.tensorType(name);
			if (dims.length < 2) {
				plan.add(new TensorPlan(name, dims, src, null, null));
				continue;
			}
			if (name.endsWith("ffn_gate_inp.weight")) {
				plan.add(new TensorPlan(name, dims, src, null, "expert router: kept at " + typeName(src)));
				continue;
			}
			if (src != TYPE_F32 && src != TYPE_F16 && src != TYPE_BF16)
				throw new IllegalArgumentException("tensor " + name + " is " + typeName(src)
						+ ": quantize reads F32, F16 and BF16 weights, start from an unquantized file");
			boolean output = name.equals("output.weight") || (tiedOutput && name.equals("token_embd.weight"));
			GgufQuantTarget format = target == GgufQuantTarget.Q2_K && q2kTakesQ3K(name) ? GgufQuantTarget.Q3_K : target;
			String note = null;
			if (output && target.bitsPerWeight < GgufQuantTarget.Q6_K.bitsPerWeight) {
				format = GgufQuantTarget.Q6_K;
				note = "output projection: Q6_K";
			}
			long row = dims[0];
			if (row % format.block != 0) {
				GgufQuantTarget fallback = format.fallback();
				String why = "row of " + row + " weights is not a multiple of " + format.block + ": ";
				if (fallback == null || row % fallback.block != 0) {
					plan.add(new TensorPlan(name, dims, src, null, why + "kept at " + typeName(src)));
					continue;
				}
				format = fallback;
				note = why + fallback;
			}
			plan.add(new TensorPlan(name, dims, src, format, note));
		}
		return plan;
	}

	/**
	 * Q2_K is a mix, as published Q2_K files are: only the token embedding and the attention query and key matrices
	 * are Q2_K; the value, attention output and feed-forward matrices (fused or per expert included) are Q3_K, which a
	 * small model needs to stay usable.
	 */
	static boolean q2kTakesQ3K(String name) {
		return name.contains(".attn_v.") || name.contains(".attn_qkv.") || name.contains(".attn_output.")
				|| name.contains(".ffn_gate") || name.contains(".ffn_up") || name.contains(".ffn_down");
	}

	private record Metadata(byte[] bytes, long count) {
	}

	/**
	 * The source's metadata entries as bytes, copied unchanged except {@link #FILE_TYPE_KEY} and
	 * {@link #QUANTIZATION_VERSION_KEY}.
	 */
	private static Metadata metadata(GgufReader r, FileChannel in, GgufQuantTarget target) throws IOException {
		long start = r.ggufFileOffset() + 24;
		ByteBuffer src = ByteBuffer.allocate(Math.toIntExact(r.metadataSectionEnd() - start))
				.order(ByteOrder.LITTLE_ENDIAN);
		while (src.hasRemaining())
			if (in.read(src, start + src.position()) < 0)
				throw new IOException("metadata section ends early");
		src.flip();
		ByteArrayOutputStream out = new ByteArrayOutputStream(src.capacity() + 128);
		long count = 0;
		boolean fileType = false;
		boolean version = false;
		while (src.hasRemaining()) {
			int entry = src.position();
			byte[] key = new byte[Math.toIntExact(src.getLong())];
			src.get(key);
			skipValue(src, src.getInt());
			String k = new String(key, StandardCharsets.UTF_8);
			if (k.equals(FILE_TYPE_KEY)) {
				out.writeBytes(uint32Entry(k, target.fileType));
				fileType = true;
			} else if (k.equals(QUANTIZATION_VERSION_KEY)) {
				out.writeBytes(uint32Entry(k, QUANTIZATION_VERSION));
				version = true;
			} else {
				out.write(src.array(), entry, src.position() - entry);
			}
			count++;
		}
		if (!fileType) {
			out.writeBytes(uint32Entry(FILE_TYPE_KEY, target.fileType));
			count++;
		}
		if (!version) {
			out.writeBytes(uint32Entry(QUANTIZATION_VERSION_KEY, QUANTIZATION_VERSION));
			count++;
		}
		return new Metadata(out.toByteArray(), count);
	}

	private static void skipValue(ByteBuffer b, int type) {
		switch (type) {
		case 0, 1, 7 -> b.position(b.position() + 1);
		case 2, 3 -> b.position(b.position() + 2);
		case 4, 5, 6 -> b.position(b.position() + 4);
		case 10, 11, 12 -> b.position(b.position() + 8);
		case 8 -> {
			long length = b.getLong();
			b.position(Math.toIntExact(b.position() + length));
		}
		case 9 -> {
			int element = b.getInt();
			long n = b.getLong();
			for (long i = 0; i < n; i++)
				skipValue(b, element);
		}
		default -> throw new IllegalArgumentException("unknown GGUF metadata value type " + type);
		}
	}

	private static byte[] uint32Entry(String key, int value) {
		byte[] k = key.getBytes(StandardCharsets.UTF_8);
		return ByteBuffer.allocate(8 + k.length + 8).order(ByteOrder.LITTLE_ENDIAN).putLong(k.length).put(k)
				.putInt(KV_UINT32).putInt(value).array();
	}

	private static void write(GgufReader r, FileChannel in, FileChannel out, List<TensorPlan> plan, Metadata meta,
			Progress progress) throws IOException {
		long[] offsets = new long[plan.size()];
		long cursor = 0;
		for (int i = 0; i < plan.size(); i++) {
			cursor = align(cursor);
			offsets[i] = cursor;
			cursor += plan.get(i).outputBytes();
		}
		writeFully(out, ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN).putInt(GGUF_MAGIC).putInt(GGUF_VERSION)
				.putLong(plan.size()).putLong(meta.count()).flip());
		writeFully(out, ByteBuffer.wrap(meta.bytes()));
		for (int i = 0; i < plan.size(); i++)
			writeTensorInfo(out, plan.get(i), offsets[i]);
		long dataStart = align(out.position());
		for (int i = 0; i < plan.size(); i++) {
			TensorPlan t = plan.get(i);
			padTo(out, dataStart + offsets[i]);
			if (t.format() == null)
				copy(in, r.tensorAbsoluteOffset(t.name()), t.outputBytes(), out);
			else
				encode(r.tensorRaw(t.name()).data(), t, out);
			if (progress != null)
				progress.tensorWritten(i, plan.size(), t);
		}
	}

	private static void writeTensorInfo(FileChannel out, TensorPlan t, long offset) throws IOException {
		byte[] name = t.name().getBytes(StandardCharsets.UTF_8);
		ByteBuffer b = ByteBuffer.allocate(8 + name.length + 4 + 8 * t.dims().length + 4 + 8)
				.order(ByteOrder.LITTLE_ENDIAN);
		b.putLong(name.length).put(name).putInt(t.dims().length);
		for (long d : t.dims())
			b.putLong(d);
		b.putInt(t.outputType()).putLong(offset);
		writeFully(out, b.flip());
	}

	/** Encodes the tensor a chunk of rows at a time, the rows of a chunk in parallel. */
	private static void encode(MemorySegment src, TensorPlan t, FileChannel out) throws IOException {
		int cols = Math.toIntExact(t.dims()[0]);
		long rows = t.weights() / cols;
		GgufQuantTarget format = t.format();
		int rowBytes = Math.toIntExact(format.encodedBytes(cols));
		int chunkRows = (int) Math.max(1, Math.min(rows, CHUNK_WEIGHTS / cols));
		byte[] chunk = new byte[chunkRows * rowBytes];
		for (long r0 = 0; r0 < rows; r0 += chunkRows) {
			int n = (int) Math.min(chunkRows, rows - r0);
			long first = r0;
			CpuThreads.forEach(n, i -> {
				float[] x = row(cols);
				readRow(src, t.sourceType(), (first + i) * cols, cols, x);
				if (format.block == GgufLegacyQuantEncoder.BLOCK)
					GgufLegacyQuantEncoder.encode(format, x, cols, chunk, i * rowBytes);
				else
					GgufKQuantEncoder.encode(format, x, cols, chunk, i * rowBytes);
			});
			writeFully(out, ByteBuffer.wrap(chunk, 0, n * rowBytes));
		}
	}

	/** Weights {@code [first, first + n)} of an F32, F16 or BF16 tensor, as floats. */
	private static void readRow(MemorySegment src, int type, long first, int n, float[] x) {
		if (type == TYPE_F32) {
			MemorySegment.copy(src, F32_LE, first * 4, x, 0, n);
			return;
		}
		short[] h = halfRow(n);
		MemorySegment.copy(src, I16_LE, first * 2, h, 0, n);
		if (type == TYPE_F16)
			for (int i = 0; i < n; i++)
				x[i] = Float.float16ToFloat(h[i]);
		else
			for (int i = 0; i < n; i++)
				x[i] = Float.intBitsToFloat((h[i] & 0xFFFF) << 16);
	}

	private static float[] row(int n) {
		float[] b = ROW.get();
		if (b.length < n) {
			b = new float[n];
			ROW.set(b);
		}
		return b;
	}

	private static short[] halfRow(int n) {
		short[] b = HALF_ROW.get();
		if (b.length < n) {
			b = new short[n];
			HALF_ROW.set(b);
		}
		return b;
	}

	private static void copy(FileChannel in, long from, long bytes, FileChannel out) throws IOException {
		for (long done = 0; done < bytes;) {
			long n = in.transferTo(from + done, bytes - done, out);
			if (n <= 0)
				throw new IOException("source ends inside a tensor at byte " + (from + done));
			done += n;
		}
	}

	private static void padTo(FileChannel out, long position) throws IOException {
		long gap = position - out.position();
		if (gap < 0)
			throw new IllegalStateException("tensor data overlaps: at " + out.position() + ", expected " + position);
		if (gap > 0)
			writeFully(out, ByteBuffer.allocate((int) gap));
	}

	private static long align(long n) {
		return (n + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
	}

	private static void writeFully(FileChannel out, ByteBuffer b) throws IOException {
		while (b.hasRemaining())
			out.write(b);
	}

	/** The name of a GGUF tensor type for messages. */
	public static String typeName(int type) {
		return switch (type) {
		case TYPE_F32 -> "F32";
		case TYPE_F16 -> "F16";
		case TYPE_BF16 -> "BF16";
		default -> {
			for (GgufQuantTarget t : GgufQuantTarget.values())
				if (t.type == type)
					yield t.name();
			yield "GGUF type " + type;
		}
		};
	}
}
