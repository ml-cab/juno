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

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * Reads of packed GGUF weight bytes held in a {@link MemorySegment}: a slice of the mapped model file, or a heap
 * segment over bytes read into a {@code byte[]} ({@link GgufReader.QuantizedTensor#data()}). GGUF is little
 * endian and its blocks are not aligned to the values inside them, so every multi-byte read is unaligned little
 * endian. Each method reads exactly what its {@code byte[]} counterpart in {@link LlamaTransformerHandler} reads.
 */
final class WeightBytes {

	static final ValueLayout.OfShort LE16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	static final ValueLayout.OfInt LE32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	static final ValueLayout.OfLong LE64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	static final ValueLayout.OfFloat LEF32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;

	/** Per-thread row buffer of {@link #row}; grown on demand, never shrunk. */
	private static final ThreadLocal<byte[]> ROW = ThreadLocal.withInitial(() -> new byte[0]);

	private WeightBytes() {
	}

	/**
	 * Bytes {@code [offset, offset + length)} of {@code w}, copied into this thread's row buffer, which is returned (the
	 * first {@code length} bytes are the row). The scalar float kernels read their row from it with the {@code byte[]}
	 * code they had before weights became segments: one bulk copy per row costs less than a bounds-checked segment
	 * read per byte, and the arithmetic stays exactly the same. The buffer is valid until this thread's next call.
	 */
	static byte[] row(MemorySegment w, long offset, int length) {
		byte[] b = ROW.get();
		if (b.length < length) {
			b = new byte[length];
			ROW.set(b);
		}
		MemorySegment.copy(w, BYTE, offset, b, 0, length);
		return b;
	}

	/** Little-endian signed 16-bit value at {@code offset}. */
	static short le16(MemorySegment w, long offset) {
		return w.get(LE16, offset);
	}

	/** The FP16 value at {@code offset}, as float. */
	static float f16(MemorySegment w, long offset) {
		return GgufReader.f16ToF32(w.get(LE16, offset));
	}

	/**
	 * All eight scales of a Q4_K / Q5_K block, from the block's first 16 bytes ({@code d}, {@code dmin}, then the 12
	 * scale bytes) read as two little-endian longs {@code h0} and {@code h1}: scale {@code j} in byte {@code j} (bits
	 * {@code 8j..8j+7}), each equal to {@link LlamaTransformerHandler#q4kScaleRaw} of the same bytes. The kernels read a
	 * block's header this way: one segment read per scale byte costs more than the block's vector loads. Byte 0..3
	 * is a scale byte's own low 6 bits; byte 4..7 joins the low nibble of scale byte {@code j + 4} with the top two
	 * bits of scale byte {@code j - 4}.
	 */
	static long q4kScales(long h0, long h1) {
		long lo = (h0 >>> 32) | (h1 << 32);
		long hi = h1 >>> 32;
		long top2 = (lo >>> 6) & 0x0303030303030303L;
		return (lo & 0x3F3F3F3FL) | (((hi & 0x0F0F0F0FL) | ((top2 & 0xFFFFFFFFL) << 4)) << 32);
	}

	/**
	 * All eight minimums of a Q4_K / Q5_K block, from its header as {@link #q4kScales} takes it; byte {@code j} is
	 * {@link LlamaTransformerHandler#q4kMinRaw} of the same bytes.
	 */
	static long q4kMins(long h0, long h1) {
		long lo = (h0 >>> 32) | (h1 << 32);
		long hi = h1 >>> 32;
		long top2 = (lo >>> 6) & 0x0303030303030303L;
		return ((lo >>> 32) & 0x3F3F3F3FL) | ((((hi >>> 4) & 0x0F0F0F0FL) | ((top2 >>> 32) << 4)) << 32);
	}

	/** Byte {@code j} of {@code packed} (0 = lowest), unsigned: a value of {@link #q4kScales} or {@link #q4kMins}. */
	static int ubyte(long packed, int j) {
		return (int) (packed >>> (j << 3)) & 0xFF;
	}

	/** Byte {@code j} of {@code packed} (0 = lowest), signed: a Q6_K scale of eight read with one {@code LE64} load. */
	static byte sbyte(long packed, int j) {
		return (byte) (packed >>> (j << 3));
	}
}
