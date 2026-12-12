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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * The SentencePiece normalizer stored as {@code tokenizer.ggml.precompiled_charsmap}: a map from UTF-8 byte
 * prefixes to replacement strings (NFKC-like folding chosen when the model was trained).
 *
 * <p>Layout: a little-endian uint32 blob size, then that many bytes of XOR-compressed compact double array
 * (one little-endian uint32 per node: BASE in bits 10-30, scaled by 256 when bit 9 is set, LEAF in bit 8,
 * LCHECK in bits 0-7 plus bit 31), then NUL-terminated replacement strings. A walk starts at the root's BASE;
 * each input byte {@code c} moves to {@code index ^ c}, which must carry LCHECK {@code c}; a LEAF node's
 * BASE leads to the node holding the replacement's offset. The longest matching prefix wins.
 */
final class PrecompiledCharsmap {

	/** A replacement for the first {@code consumed} input bytes. */
	record Match(int consumed, byte[] replacement) {
	}

	private final int[] nodes;
	private final byte[] replacements;

	/**
	 * @throws IllegalArgumentException when the blob size runs past the data
	 */
	PrecompiledCharsmap(byte[] blob) {
		if (blob.length < 4)
			throw new IllegalArgumentException("precompiled charsmap of " + blob.length + " bytes has no size field");
		ByteBuffer b = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN);
		long size = b.getInt(0) & 0xFFFFFFFFL;
		if (size % 4 != 0 || 4 + size > blob.length)
			throw new IllegalArgumentException(
					"precompiled charsmap declares " + size + " array bytes in a blob of " + blob.length);
		nodes = new int[(int) (size / 4)];
		for (int i = 0; i < nodes.length; i++)
			nodes[i] = b.getInt(4 + 4 * i);
		replacements = java.util.Arrays.copyOfRange(blob, 4 + (int) size, blob.length);
	}

	/**
	 * The longest prefix of {@code in[from, to)} the map replaces, or {@code null}. A NUL byte ends the walk.
	 *
	 * @throws IllegalStateException when the map points outside itself
	 */
	Match longestPrefix(byte[] in, int from, int to) {
		if (nodes.length == 0)
			return null;
		int index = base(0);
		int length = 0;
		int offset = 0;
		for (int p = from; p < to; p++) {
			int c = in[p] & 0xFF;
			if (c == 0)
				break;
			index ^= c;
			if (lcheck(index) != c)
				break;
			boolean leaf = ((node(index) >>> 8) & 1) != 0;
			index ^= base(index);
			if (leaf) {
				length = p - from + 1;
				offset = node(index) & 0x7FFFFFFF;
			}
		}
		if (length == 0)
			return null;
		if (offset >= replacements.length)
			throw new IllegalStateException("precompiled charsmap replacement offset " + offset + " is outside "
					+ replacements.length + " bytes");
		int end = offset;
		while (end < replacements.length && replacements[end] != 0)
			end++;
		if (end == replacements.length)
			throw new IllegalStateException("precompiled charsmap replacement at " + offset + " is not terminated");
		return new Match(length, java.util.Arrays.copyOfRange(replacements, offset, end));
	}

	private int node(int index) {
		if (index < 0 || index >= nodes.length)
			throw new IllegalStateException("precompiled charsmap node " + index + " is outside " + nodes.length);
		return nodes[index];
	}

	private int base(int index) {
		int n = node(index);
		return (n >>> 10) << ((n & (1 << 9)) >>> 6);
	}

	private int lcheck(int index) {
		return node(index) & ((1 << 31) | 0xFF);
	}
}
