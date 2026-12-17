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

import java.util.Arrays;
import java.util.Comparator;

/**
 * A byte-string trie as one sorted array: the keys (UTF-8 pieces) sorted by unsigned bytes, a walk narrows the
 * range of keys sharing the bytes read so far by binary search. No node objects, so a 250k-piece vocabulary
 * costs its own bytes plus two ints per key. When two keys are equal, the one added last wins.
 */
final class SortedByteTrie {

	/** Receives each key that is a prefix of the input: its value and its length in bytes. */
	@FunctionalInterface
	interface PrefixVisitor {
		void visit(int value, int length);
	}

	private final byte[][] keys;
	private final int[] values;

	/** @param keys the keys; {@code values[i]} belongs to {@code keys[i]} */
	SortedByteTrie(byte[][] keys, int[] values) {
		Integer[] order = new Integer[keys.length];
		for (int i = 0; i < order.length; i++)
			order[i] = i;
		Comparator<Integer> byKey = (a, b) -> Arrays.compareUnsigned(keys[a], keys[b]);
		Arrays.sort(order, byKey.thenComparing(Comparator.naturalOrder()));
		this.keys = new byte[order.length][];
		this.values = new int[order.length];
		for (int i = 0; i < order.length; i++) {
			this.keys[i] = keys[order[i]];
			this.values[i] = values[order[i]];
		}
	}

	/** Visits every key that is a prefix of {@code in[from, to)}, shortest first. */
	void prefixes(byte[] in, int from, int to, PrefixVisitor visitor) {
		int lo = 0;
		int hi = keys.length;
		for (int depth = 0; from + depth < to && lo < hi; depth++) {
			int c = in[from + depth] & 0xFF;
			lo = lowerBound(lo, hi, depth, c);
			hi = lowerBound(lo, hi, depth, c + 1);
			// keys of exactly depth + 1 bytes sort first in the range; the last of equal keys wins
			int match = -1;
			while (lo < hi && keys[lo].length == depth + 1)
				match = lo++;
			if (match >= 0)
				visitor.visit(values[match], depth + 1);
		}
	}

	/** The longest key that is a prefix of {@code in[from, to)}: its length in bytes, or 0. */
	int longestPrefix(byte[] in, int from, int to) {
		int[] longest = { 0 };
		prefixes(in, from, to, (value, length) -> longest[0] = length);
		return longest[0];
	}

	/** First index in {@code [lo, hi)} whose byte at {@code depth} is at least {@code c} (all keys there are longer). */
	private int lowerBound(int lo, int hi, int depth, int c) {
		while (lo < hi) {
			int mid = (lo + hi) >>> 1;
			byte[] k = keys[mid];
			int b = depth < k.length ? k[depth] & 0xFF : -1;
			if (b < c)
				lo = mid + 1;
			else
				hi = mid;
		}
		return lo;
	}
}
