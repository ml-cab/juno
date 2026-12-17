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

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.UnsupportedModelException;

/**
 * The tokenizer of the JinaBERT v1 rerankers ({@code tokenizer.ggml.pre} {@code jina-v1-en}), as the published
 * {@code tokenizer.json} defines it: NFC, lower case, a whitespace split into word runs and punctuation runs
 * ({@code \w+|[^\w\s]+}), then character-level BPE inside each run (merges by rank, no byte-level mapping, an
 * unknown character becomes {@code <unk>}). Pairs take the RoBERTa form {@code <s> q </s></s> d </s>}, every token
 * type 0. Vocabulary and merges come from the GGUF. Immutable, thread-safe.
 */
public final class LowercaseBpeTokenizer implements PairTokenizer {

	private static final Pattern SPLIT = Pattern.compile("\\w+|[^\\w\\s]+", Pattern.UNICODE_CHARACTER_CLASS);

	private final String[] vocab;
	private final Map<String, Integer> ids = new HashMap<>();
	private final Map<String, Integer> ranks = new HashMap<>();
	private final int bos, eos, unk, pad;

	private LowercaseBpeTokenizer(String[] vocab, String[] merges, int bos, int eos, int unk, int pad) {
		this.vocab = vocab;
		for (int i = 0; i < vocab.length; i++)
			ids.putIfAbsent(vocab[i], i);
		for (int i = 0; i < merges.length; i++)
			ranks.putIfAbsent(merges[i], i);
		this.bos = bos;
		this.eos = eos;
		this.unk = unk;
		this.pad = pad;
	}

	/** Whether the file declares this tokenizer. */
	public static boolean declares(GgufReader r) {
		return "jina-v1-en".equals(r.metaString("tokenizer.ggml.pre"));
	}

	/** @throws UnsupportedModelException naming the key when the vocabulary or merges are missing */
	public static LowercaseBpeTokenizer load(GgufReader r) throws UnsupportedModelException {
		Object[] tokens = (Object[]) r.meta("tokenizer.ggml.tokens");
		Object[] merges = (Object[]) r.meta("tokenizer.ggml.merges");
		if (tokens == null || merges == null)
			throw new UnsupportedModelException("jina-v1-en needs tokenizer.ggml.tokens and tokenizer.ggml.merges");
		String[] v = new String[tokens.length], m = new String[merges.length];
		for (int i = 0; i < v.length; i++)
			v[i] = (String) tokens[i];
		for (int i = 0; i < m.length; i++)
			m[i] = (String) merges[i];
		return new LowercaseBpeTokenizer(v, m, (int) r.metaLong("tokenizer.ggml.bos_token_id", 0),
				(int) r.metaLong("tokenizer.ggml.seperator_token_id", r.metaLong("tokenizer.ggml.eos_token_id", 2)),
				(int) r.metaLong("tokenizer.ggml.unknown_token_id", 3), (int) r.metaLong("tokenizer.ggml.padding_token_id", 1));
	}

	/** The tokens of one text, without special tokens. */
	int[] body(String text) {
		String norm = Normalizer.normalize(text, Normalizer.Form.NFC).toLowerCase(Locale.ROOT);
		List<Integer> out = new ArrayList<>();
		Matcher mt = SPLIT.matcher(norm);
		while (mt.find())
			for (String piece : merge(mt.group()))
				out.add(ids.getOrDefault(piece, unk));
		return out.stream().mapToInt(Integer::intValue).toArray();
	}

	/** Character BPE of one run: repeatedly merge the adjacent pair of lowest rank. */
	private List<String> merge(String word) {
		List<String> sym = new ArrayList<>();
		word.codePoints().forEach(cp -> sym.add(new String(Character.toChars(cp))));
		while (sym.size() > 1) {
			int best = -1, bestRank = Integer.MAX_VALUE;
			for (int i = 0; i + 1 < sym.size(); i++) {
				Integer rk = ranks.get(sym.get(i) + " " + sym.get(i + 1));
				if (rk != null && rk < bestRank) {
					bestRank = rk;
					best = i;
				}
			}
			if (best < 0)
				break;
			sym.set(best, sym.get(best) + sym.get(best + 1));
			sym.remove(best + 1);
		}
		return sym;
	}

	@Override
	public int[] encodePair(String query, String document) {
		int[] q = body(query), d = body(document);
		int[] out = new int[q.length + d.length + 4];
		out[0] = bos;
		System.arraycopy(q, 0, out, 1, q.length);
		out[q.length + 1] = eos;
		out[q.length + 2] = eos;
		System.arraycopy(d, 0, out, q.length + 3, d.length);
		out[out.length - 1] = eos;
		return out;
	}

	@Override
	public int[] encode(String text) {
		int[] b = body(text);
		int[] out = new int[b.length + 2];
		out[0] = bos;
		System.arraycopy(b, 0, out, 1, b.length);
		out[out.length - 1] = eos;
		return out;
	}

	@Override
	public String decode(int[] tokenIds) {
		StringBuilder sb = new StringBuilder();
		for (int id : tokenIds)
			sb.append(decodeToken(id));
		return sb.toString();
	}

	@Override
	public String decodeToken(int tokenId) {
		return tokenId >= 0 && tokenId < vocab.length ? vocab[tokenId] : "";
	}

	@Override
	public int bosTokenId() {
		return bos;
	}

	@Override
	public int eosTokenId() {
		return eos;
	}

	@Override
	public int padTokenId() {
		return pad;
	}

	@Override
	public int vocabSize() {
		return vocab.length;
	}

	@Override
	public String modelType() {
		return "jina-v1-en";
	}

	@Override
	public boolean isReady() {
		return true;
	}
}
