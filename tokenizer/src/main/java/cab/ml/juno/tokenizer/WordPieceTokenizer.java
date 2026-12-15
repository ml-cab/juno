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
import java.util.Map;

import cab.ml.juno.node.GgufReader;

/**
 * WordPiece tokenizer for vocabularies declared {@code tokenizer.ggml.model = bert} (the BERT encoder family).
 *
 * <p>Cleanup and split, per code point: Unicode whitespace ends a word; NUL, U+FFFD and every {@code \p{C}}
 * code point are dropped; when accents are stripped the text is NFD-decomposed first and every {@code \p{M}}
 * code point is dropped; when the vocabulary is uncased each code point is lower-cased; every {@code \p{P}}
 * code point, every {@code \p{S}} code point below U+007F and every CJK ideograph is a word of its own.
 *
 * <p>Each word is matched greedily, longest piece first, as {@code U+2581 + word}: the first piece therefore
 * carries the word-start marker the file's converter stored, the later pieces are bare. A word with any
 * position no piece covers becomes one unknown token. Every encoding is {@code [CLS] ... [SEP]}; all tokens
 * have token type 0. Nothing is truncated here: the caller checks the model's context length.
 */
public final class WordPieceTokenizer implements PairTokenizer {

	static final String WORD_START = "▁";

	private final String[] vocab;
	private final Map<String, Integer> pieceToId;
	private final int maxPieceChars;
	private final int clsId;
	private final int sepId;
	private final int unkId;
	private final int padId;
	private final boolean lowercase;
	private final boolean stripAccents;

	/**
	 * @param vocab        pieces by id; word-start pieces carry {@code U+2581}
	 * @param lowercase    lower-case the text (uncased vocabulary)
	 * @param stripAccents NFD-decompose and drop combining marks
	 * @throws IllegalArgumentException when a special id is outside the vocabulary
	 */
	public WordPieceTokenizer(String[] vocab, int clsId, int sepId, int unkId, int padId, boolean lowercase,
			boolean stripAccents) {
		for (int special : new int[] { clsId, sepId, unkId, padId })
			if (special < 0 || special >= vocab.length)
				throw new IllegalArgumentException(
						"WordPiece special token id " + special + " is outside the vocabulary of " + vocab.length);
		this.vocab = vocab.clone();
		this.pieceToId = new HashMap<>(vocab.length * 2);
		int max = 1;
		for (int i = 0; i < vocab.length; i++) {
			pieceToId.putIfAbsent(vocab[i], i);
			max = Math.max(max, vocab[i].length());
		}
		this.maxPieceChars = max;
		this.clsId = clsId;
		this.sepId = sepId;
		this.unkId = unkId;
		this.padId = padId;
		this.lowercase = lowercase;
		this.stripAccents = stripAccents;
	}

	/**
	 * Reads the vocabulary and special ids from a {@code bert} vocabulary. {@code [CLS]} is
	 * {@code tokenizer.ggml.cls_token_id}, else the BOS id; {@code [SEP]} is
	 * {@code tokenizer.ggml.seperator_token_id} (the key's spelling), else the EOS id. Lower-casing follows
	 * {@code tokenizer.ggml.normalizer.lowercase} (default true); accent stripping follows
	 * {@code tokenizer.ggml.normalizer.strip_accents}, defaulting to the lower-casing choice.
	 *
	 * @throws IllegalArgumentException when the file's tokenizer is not {@code bert} or has no vocabulary
	 */
	public static WordPieceTokenizer load(GgufReader r) {
		String model = r.metaString("tokenizer.ggml.model");
		if (!"bert".equals(model))
			throw new IllegalArgumentException(
					"WordPiece needs tokenizer.ggml.model = bert; this file declares '" + model + "'");
		Object[] raw = (Object[]) r.meta("tokenizer.ggml.tokens");
		if (raw == null || raw.length == 0)
			throw new IllegalArgumentException("GGUF file has no tokenizer.ggml.tokens metadata");
		String[] vocab = new String[raw.length];
		for (int i = 0; i < raw.length; i++)
			vocab[i] = (String) raw[i];
		int bos = (int) r.metaLong("tokenizer.ggml.bos_token_id", 101);
		int eos = (int) r.metaLong("tokenizer.ggml.eos_token_id", 102);
		int cls = (int) r.metaLong("tokenizer.ggml.cls_token_id", bos);
		int sep = (int) r.metaLong("tokenizer.ggml.seperator_token_id", eos);
		int unk = (int) r.metaLong("tokenizer.ggml.unknown_token_id", 100);
		int pad = (int) r.metaLong("tokenizer.ggml.padding_token_id", 0);
		boolean lower = r.metaBool("tokenizer.ggml.normalizer.lowercase", true);
		boolean strip = r.metaBool("tokenizer.ggml.normalizer.strip_accents", lower);
		return new WordPieceTokenizer(vocab, cls, sep, unk, pad, lower, strip);
	}

	@Override
	public int[] encode(String text) {
		List<String> words = words(text);
		int[] out = new int[words.size() * 2 + 2];
		int n = 0;
		out[n++] = clsId;
		for (String word : words) {
			if (out.length - n < word.length() + 2)
				out = java.util.Arrays.copyOf(out, Math.max(out.length * 2, n + word.length() + 2));
			n = matchWord(word, out, n);
		}
		out[n++] = sepId;
		return n == out.length ? out : java.util.Arrays.copyOf(out, n);
	}

	/**
	 * The BERT pair form {@code [CLS] query [SEP] document [SEP]} (a cross-encoder's input). Its token types are 0 up to
	 * and including the first {@code [SEP]} and 1 after it; the encoder derives them from that {@code [SEP]}.
	 */
	@Override
	public int[] encodePair(String query, String document) {
		int[] q = encode(query), d = encode(document);
		int[] out = java.util.Arrays.copyOf(q, q.length + d.length - 1);
		System.arraycopy(d, 1, out, q.length, d.length - 1);
		return out;
	}

	/** The {@code [SEP]} id. */
	public int sepTokenId() {
		return sepId;
	}

	/** Appends the pieces of one word at {@code out[n]}, or one unknown token; returns the new length. */
	private int matchWord(String word, int[] out, int n) {
		String w = WORD_START + word;
		int len = w.length();
		int start = n;
		for (int i = 0; i < len;) {
			int matched = -1;
			for (int j = Math.min(len, i + maxPieceChars); j > i; j--) {
				Integer id = pieceToId.get(w.substring(i, j));
				if (id != null) {
					out[n++] = id;
					matched = j;
					break;
				}
			}
			if (matched < 0) {
				out[start] = unkId;
				return start + 1;
			}
			i = matched;
		}
		return n;
	}

	/** The words of {@code text} after cleanup and split (package-visible for tests). */
	List<String> words(String text) {
		String s = stripAccents ? Normalizer.normalize(text, Normalizer.Form.NFD) : text;
		List<String> words = new ArrayList<>();
		StringBuilder cur = new StringBuilder();
		for (int i = 0; i < s.length();) {
			int cp = s.codePointAt(i);
			i += Character.charCount(cp);
			if (isWhitespace(cp)) {
				flush(cur, words);
				continue;
			}
			int type = Character.getType(cp);
			if (cp == 0 || cp == 0xFFFD || isOther(type))
				continue;
			if (stripAccents && isMark(type))
				continue;
			int c = lowercase ? Character.toLowerCase(cp) : cp;
			if (isPunctuation(type) || (cp < 0x7F && isSymbol(type)) || isCjk(cp)) {
				flush(cur, words);
				words.add(new String(Character.toChars(c)));
			} else {
				cur.appendCodePoint(c);
			}
		}
		flush(cur, words);
		return words;
	}

	private static void flush(StringBuilder cur, List<String> words) {
		if (cur.length() > 0) {
			words.add(cur.toString());
			cur.setLength(0);
		}
	}

	/** The whitespace set of the reference cleanup (not {@link Character#isWhitespace}). */
	static boolean isWhitespace(int cp) {
		return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680
				|| (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F
				|| cp == 0x3000;
	}

	/** {@code \p{C}}: control, format, surrogate, private use, unassigned. */
	private static boolean isOther(int type) {
		return type == Character.CONTROL || type == Character.FORMAT || type == Character.SURROGATE
				|| type == Character.PRIVATE_USE || type == Character.UNASSIGNED;
	}

	/** {@code \p{M}}. */
	private static boolean isMark(int type) {
		return type == Character.NON_SPACING_MARK || type == Character.ENCLOSING_MARK
				|| type == Character.COMBINING_SPACING_MARK;
	}

	/** {@code \p{P}}. */
	private static boolean isPunctuation(int type) {
		return type == Character.CONNECTOR_PUNCTUATION || type == Character.DASH_PUNCTUATION
				|| type == Character.START_PUNCTUATION || type == Character.END_PUNCTUATION
				|| type == Character.INITIAL_QUOTE_PUNCTUATION || type == Character.FINAL_QUOTE_PUNCTUATION
				|| type == Character.OTHER_PUNCTUATION;
	}

	/** {@code \p{S}}. */
	private static boolean isSymbol(int type) {
		return type == Character.MATH_SYMBOL || type == Character.CURRENCY_SYMBOL
				|| type == Character.MODIFIER_SYMBOL || type == Character.OTHER_SYMBOL;
	}

	/** CJK ideograph blocks, as the BERT basic tokenizer lists them. */
	static boolean isCjk(int cp) {
		return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2A6DF)
				|| (cp >= 0x2A700 && cp <= 0x2B73F) || (cp >= 0x2B740 && cp <= 0x2B81F)
				|| (cp >= 0x2B920 && cp <= 0x2CEAF) || (cp >= 0xF900 && cp <= 0xFAFF)
				|| (cp >= 0x2F800 && cp <= 0x2FA1F);
	}

	@Override
	public String decode(int[] tokenIds) {
		StringBuilder sb = new StringBuilder();
		for (int id : tokenIds)
			sb.append(decodeToken(id));
		return sb.length() > 0 && sb.charAt(0) == ' ' ? sb.substring(1) : sb.toString();
	}

	/** A word-start piece decodes with a leading space; {@code [CLS]}, {@code [SEP]} and padding decode empty. */
	@Override
	public String decodeToken(int tokenId) {
		if (tokenId == clsId || tokenId == sepId || tokenId == padId || tokenId < 0 || tokenId >= vocab.length)
			return "";
		String piece = vocab[tokenId];
		return piece.startsWith(WORD_START) ? " " + piece.substring(WORD_START.length()) : piece;
	}

	@Override
	public int bosTokenId() {
		return clsId;
	}

	@Override
	public int eosTokenId() {
		return sepId;
	}

	@Override
	public int padTokenId() {
		return padId;
	}

	@Override
	public int vocabSize() {
		return vocab.length;
	}

	@Override
	public String modelType() {
		return "bert";
	}

	@Override
	public boolean isReady() {
		return true;
	}
}
