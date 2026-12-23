package cab.ml.juno.tokenizer;

import java.util.Arrays;
import java.util.List;

import cab.ml.juno.tokenizer.GgufTokenizer.Sym;

/**
 * The merge loop {@link QueuedMerges} replaced, kept as its oracle: look at every adjacent pair, merge the one with the
 * highest score (the leftmost of equals), start again. Plain to read and quadratic: seconds on a few thousand words.
 */
final class RescanningMerges {

	private RescanningMerges() {
	}

	/** The ids {@code tokenizer} gives {@code text} by this loop, without an opening BOS. */
	static int[] encode(GgufTokenizer tokenizer, String text) {
		List<Sym> syms = tokenizer.symbols(text);
		while (true) {
			Sym best = null;
			int at = -1;
			for (int i = 0; i + 1 < syms.size(); i++) {
				Sym joined = tokenizer.join(syms.get(i).piece() + syms.get(i + 1).piece());
				if (joined != null && (best == null || joined.score() > best.score())) {
					best = joined;
					at = i;
				}
			}
			if (best == null)
				return syms.stream().mapToInt(Sym::id).toArray();
			syms.set(at, best);
			syms.remove(at + 1);
		}
	}

	/** What {@link GgufTokenizer#encode} gives, without the opening BOS it adds. */
	static int[] withoutBos(GgufTokenizer tokenizer, String text, boolean addsBos) {
		int[] ids = tokenizer.encode(text);
		return addsBos ? Arrays.copyOfRange(ids, 1, ids.length) : ids;
	}
}
