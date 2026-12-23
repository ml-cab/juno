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
import java.util.List;
import java.util.function.Function;

import cab.ml.juno.tokenizer.GgufTokenizer.Sym;

/**
 * Merges a run of symbols in the order a rescan of the whole run after every merge would give, the highest score first
 * and the leftmost of equals, in time that grows with the run's length times its logarithm, not with its square. A long
 * prompt of a vocabulary without pre-tokens is one run.
 *
 * <p>
 * Symbols stay at the position they start with, linked to their living neighbours. Every position holds the key of the
 * pair it forms with its right neighbour: the score above, the position below, so the smallest key is the next merge.
 * Each key is queued once when the pair appears. A queued key that no longer equals its position's key belongs to a pair
 * that is gone, and is dropped.
 */
final class QueuedMerges {

	/** The key of a position that forms no pair; larger than any real one. */
	private static final long NONE = Long.MAX_VALUE;

	private final Function<String, Sym> join;
	private final Sym[] symbols;
	/** What the symbol at a position and its right neighbour merge into, while {@link #keys} holds a key there. */
	private final Sym[] joined;
	private final long[] keys;
	private final int[] previous;
	private final int[] next;
	/** Binary heap, smallest key first. */
	private final long[] heap;
	private int queued;

	/**
	 * Merges {@code symbols} in place until no adjacent pair can be joined.
	 *
	 * @param join the symbol a joined piece is, with its score, or {@code null} when the vocabulary has no such piece
	 */
	static void run(List<Sym> symbols, Function<String, Sym> join) {
		if (symbols.size() < 2)
			return;
		QueuedMerges merges = new QueuedMerges(symbols.toArray(Sym[]::new), join);
		merges.run();
		symbols.clear();
		for (int i = 0; i < merges.symbols.length; i = merges.next[i])
			symbols.add(merges.symbols[i]);
	}

	private QueuedMerges(Sym[] symbols, Function<String, Sym> join) {
		int n = symbols.length;
		this.join = join;
		this.symbols = symbols;
		joined = new Sym[n];
		keys = new long[n];
		previous = new int[n];
		next = new int[n];
		Arrays.setAll(previous, i -> i - 1);
		Arrays.setAll(next, i -> i + 1);
		heap = new long[3 * n]; // one key per first pair, and at most two more per merge
	}

	private void run() {
		for (int i = 0; i < symbols.length; i++)
			pair(i);
		while (queued > 0) {
			long key = poll();
			int left = (int) key;
			if (key != keys[left])
				continue;
			int right = next[left];
			symbols[left] = joined[left];
			keys[right] = NONE;
			next[left] = next[right];
			if (next[left] < symbols.length)
				previous[next[left]] = left;
			pair(left);
			if (previous[left] >= 0)
				pair(previous[left]);
		}
	}

	/** Sets the key of the pair that starts at {@code left}, and queues it. */
	private void pair(int left) {
		int right = next[left];
		Sym merged = right < symbols.length ? join.apply(symbols[left].piece() + symbols[right].piece()) : null;
		joined[left] = merged;
		keys[left] = merged == null ? NONE : key(merged.score(), left);
		if (merged != null)
			offer(keys[left]);
	}

	/** Orders as the score does, reversed, then as the position does. */
	private static long key(float score, int position) {
		int bits = Float.floatToIntBits(score + 0f); // a negative zero equals zero
		int ascending = bits ^ bits >> 31 & 0x7fffffff;
		return (long) ~ascending << 32 | position;
	}

	private void offer(long key) {
		int at = queued++;
		while (at > 0 && heap[at - 1 >> 1] > key) {
			heap[at] = heap[at - 1 >> 1];
			at = at - 1 >> 1;
		}
		heap[at] = key;
	}

	private long poll() {
		long first = heap[0], moved = heap[--queued];
		int at = 0;
		for (int child = 1; child < queued; child = 2 * at + 1) {
			if (child + 1 < queued && heap[child + 1] < heap[child])
				child++;
			if (heap[child] >= moved)
				break;
			heap[at] = heap[child];
			at = child;
		}
		heap[at] = moved;
		return first;
	}
}
