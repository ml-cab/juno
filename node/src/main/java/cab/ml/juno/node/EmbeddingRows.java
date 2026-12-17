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
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * A token-embedding table read one row at a time. F32, F16 and Q8_0 tables stay in the file's bytes and each row
 * is decoded when asked for, so a 250k-piece multilingual vocabulary costs its file size, not four bytes per
 * value; any other type is decoded whole at load. A decoded row equals the same row of
 * {@link GgufReader#tensor}. Immutable, safe for concurrent reads.
 */
final class EmbeddingRows {

	private static final int F32 = 0, F16 = 1, Q8_0 = 8;
	private static final int Q8_0_BLOCK = 32, Q8_0_BYTES = 34;
	private static final ValueLayout.OfFloat F32_LE = ValueLayout.JAVA_FLOAT_UNALIGNED
			.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfShort F16_LE = ValueLayout.JAVA_SHORT_UNALIGNED
			.withOrder(ByteOrder.LITTLE_ENDIAN);

	private final int width;
	private final int rows;
	private final int type;
	private final MemorySegment raw;
	private final float[] full;

	/**
	 * @throws UnsupportedModelException when the tensor is missing or not {@code [width][rows]}
	 */
	EmbeddingRows(GgufReader r, String name, int width) throws IOException {
		if (!r.hasTensor(name))
			throw new UnsupportedModelException("Encoder tensor missing: " + name);
		long[] dims = r.tensorDims(name);
		if (dims.length != 2 || dims[0] != width)
			throw new UnsupportedModelException(
					"Encoder tensor " + name + " has width " + dims[0] + ", the config needs " + width);
		this.width = width;
		this.rows = Math.toIntExact(dims[1]);
		GgufReader.QuantizedTensor t = r.tensorRaw(name);
		boolean rowWise = t.type() == F32 || t.type() == F16 || (t.type() == Q8_0 && width % Q8_0_BLOCK == 0);
		this.type = t.type();
		this.raw = rowWise ? t.data() : null;
		this.full = rowWise ? null : r.tensor(name);
	}

	int rows() {
		return rows;
	}

	/** Adds row {@code id} to {@code out[0, width)}. */
	void addRow(int id, float[] out) {
		if (full != null) {
			for (int c = 0, o = id * width; c < width; c++)
				out[c] += full[o + c];
			return;
		}
		switch (type) {
		case F32 -> {
			long o = (long) id * width * 4;
			for (int c = 0; c < width; c++, o += 4)
				out[c] += raw.get(F32_LE, o);
		}
		case F16 -> {
			long o = (long) id * width * 2;
			for (int c = 0; c < width; c++, o += 2)
				out[c] += GgufReader.f16ToF32(raw.get(F16_LE, o));
		}
		default -> { // Q8_0: per 32 values an F16 scale and 32 signed bytes
			long o = (long) id * (width / Q8_0_BLOCK) * Q8_0_BYTES;
			for (int c = 0; c < width; c += Q8_0_BLOCK, o += Q8_0_BYTES) {
				float d = GgufReader.f16ToF32(raw.get(F16_LE, o));
				for (int j = 0; j < Q8_0_BLOCK; j++)
					out[c + j] += d * raw.get(ValueLayout.JAVA_BYTE, o + 2 + j);
			}
		}
		}
	}
}
