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

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

import cab.ml.juno.node.GgufReader;

/**
 * SentencePiece-Unigram tokenizer for vocabularies declared {@code tokenizer.ggml.model = t5} (the XLM-RoBERTa
 * and T5 families).
 *
 * <p>Normalization, over UTF-8 bytes: a user-defined piece is kept as it is; else the longest prefix the
 * precompiled charsmap replaces is replaced; else one code point is copied (an invalid byte becomes U+FFFD).
 * Spaces in the result become {@code U+2581}: with {@code remove_extra_whitespaces} runs of spaces are dropped
 * and every run of other bytes is preceded by one {@code U+2581}; without it every space is kept and
 * {@code add_space_prefix} puts one {@code U+2581} before the first run.
 *
 * <p>Segmentation is the Viterbi best path: walking one code point at a time, every piece that starts there
 * extends the best path ending there by its score (user-defined pieces score 0); a code point no single piece
 * covers becomes the unknown token at the lowest normal score minus 10. Consecutive unknown tokens merge.
 * Scores are summed in double, so ties resolve as in the original implementation.
 *
 * <p>{@link #encode} adds BOS and EOS as the file declares; {@link #encodePair} gives
 * {@code BOS q EOS SEP d EOS}, the RoBERTa pair form (all token type 0). Nothing is truncated here.
 */
public final class UnigramTokenizer implements PairTokenizer {

	/** GGUF {@code tokenizer.ggml.token_type} values. */
	static final int NORMAL = 1;
	static final int UNKNOWN = 2;
	static final int CONTROL = 3;
	static final int USER_DEFINED = 4;
	static final int UNUSED = 5;

	private static final byte[] SPACE = "▁".getBytes(StandardCharsets.UTF_8);
	private static final byte[] REPLACEMENT = "�".getBytes(StandardCharsets.UTF_8);
	private static final double UNKNOWN_PENALTY = 10.0;

	private final String[] pieces;
	private final float[] scores;
	private final int[] types;
	private final SortedByteTrie pieceTrie;
	private final SortedByteTrie userDefinedTrie;
	private final PrecompiledCharsmap charsmap;
	private final double unknownScore;
	private final int bosId;
	private final int eosId;
	private final int sepId;
	private final int unkId;
	private final int padId;
	private final boolean addBos;
	private final boolean addEos;
	private final boolean addSpacePrefix;
	private final boolean removeExtraWhitespaces;

	/**
	 * @param pieces    pieces by id, spaces stored as {@code U+2581}
	 * @param scores    log-probability per piece
	 * @param types     GGUF token type per piece
	 * @param charsmap  the precompiled charsmap blob, or {@code null} for none
	 * @throws IllegalArgumentException when the arrays differ in length or a special id is outside the vocabulary
	 */
	public UnigramTokenizer(String[] pieces, float[] scores, int[] types, byte[] charsmap, int bosId, int eosId,
			int sepId, int unkId, int padId, boolean addBos, boolean addEos, boolean addSpacePrefix,
			boolean removeExtraWhitespaces) {
		if (scores.length != pieces.length || types.length != pieces.length)
			throw new IllegalArgumentException("Unigram vocabulary of " + pieces.length + " pieces has "
					+ scores.length + " scores and " + types.length + " token types");
		for (int special : new int[] { bosId, eosId, sepId, unkId, padId })
			if (special < 0 || special >= pieces.length)
				throw new IllegalArgumentException(
						"Unigram special token id " + special + " is outside the vocabulary of " + pieces.length);
		this.pieces = pieces.clone();
		this.scores = scores.clone();
		this.types = types.clone();
		int nTrie = 0;
		int nUser = 0;
		double min = Double.MAX_VALUE;
		for (int i = 0; i < pieces.length; i++) {
			if (types[i] == NORMAL)
				min = Math.min(min, scores[i]);
			if (types[i] == NORMAL || types[i] == USER_DEFINED || types[i] == UNUSED)
				nTrie++;
			if (types[i] == USER_DEFINED)
				nUser++;
		}
		byte[][] trieKeys = new byte[nTrie][];
		int[] trieIds = new int[nTrie];
		byte[][] userKeys = new byte[nUser][];
		for (int i = 0, t = 0, u = 0; i < pieces.length; i++) {
			if (types[i] == NORMAL || types[i] == USER_DEFINED || types[i] == UNUSED) {
				trieKeys[t] = pieces[i].getBytes(StandardCharsets.UTF_8);
				trieIds[t++] = i;
			}
			if (types[i] == USER_DEFINED)
				userKeys[u++] = pieces[i].getBytes(StandardCharsets.UTF_8);
		}
		this.pieceTrie = new SortedByteTrie(trieKeys, trieIds);
		this.userDefinedTrie = new SortedByteTrie(userKeys, new int[nUser]);
		this.charsmap = charsmap == null || charsmap.length == 0 ? null : new PrecompiledCharsmap(charsmap);
		this.unknownScore = (min == Double.MAX_VALUE ? 0.0 : min) - UNKNOWN_PENALTY;
		this.bosId = bosId;
		this.eosId = eosId;
		this.sepId = sepId;
		this.unkId = unkId;
		this.padId = padId;
		this.addBos = addBos;
		this.addEos = addEos;
		this.addSpacePrefix = addSpacePrefix;
		this.removeExtraWhitespaces = removeExtraWhitespaces;
	}

	/**
	 * Reads a {@code t5} vocabulary: pieces, scores, token types, the charsmap and the special ids. SEP is
	 * {@code tokenizer.ggml.seperator_token_id} (the key's spelling), else EOS. BOS/EOS addition defaults to
	 * false/true, space prefix and whitespace merging to false, when the file does not say.
	 *
	 * @throws IllegalArgumentException when the file's tokenizer is not {@code t5} or a table is missing
	 */
	public static UnigramTokenizer load(GgufReader r) {
		String model = r.metaString("tokenizer.ggml.model");
		if (!"t5".equals(model))
			throw new IllegalArgumentException(
					"Unigram needs tokenizer.ggml.model = t5; this file declares '" + model + "'");
		Object[] rawPieces = (Object[]) r.meta("tokenizer.ggml.tokens");
		Object[] rawScores = (Object[]) r.meta("tokenizer.ggml.scores");
		Object[] rawTypes = (Object[]) r.meta("tokenizer.ggml.token_type");
		if (rawPieces == null || rawScores == null || rawTypes == null || rawPieces.length == 0)
			throw new IllegalArgumentException(
					"Unigram needs tokenizer.ggml.tokens, tokenizer.ggml.scores and tokenizer.ggml.token_type");
		String[] pieces = new String[rawPieces.length];
		float[] scores = new float[rawScores.length];
		int[] types = new int[rawTypes.length];
		for (int i = 0; i < pieces.length; i++)
			pieces[i] = (String) rawPieces[i];
		for (int i = 0; i < scores.length; i++)
			scores[i] = ((Number) rawScores[i]).floatValue();
		for (int i = 0; i < types.length; i++)
			types[i] = ((Number) rawTypes[i]).intValue();
		Object[] rawMap = (Object[]) r.meta("tokenizer.ggml.precompiled_charsmap");
		byte[] map = null;
		if (rawMap != null) {
			map = new byte[rawMap.length];
			for (int i = 0; i < map.length; i++)
				map[i] = ((Number) rawMap[i]).byteValue();
		}
		int bos = (int) r.metaLong("tokenizer.ggml.bos_token_id", 0);
		int eos = (int) r.metaLong("tokenizer.ggml.eos_token_id", 2);
		int sep = (int) r.metaLong("tokenizer.ggml.seperator_token_id", eos);
		int unk = (int) r.metaLong("tokenizer.ggml.unknown_token_id", 3);
		int pad = (int) r.metaLong("tokenizer.ggml.padding_token_id", 1);
		return new UnigramTokenizer(pieces, scores, types, map, bos, eos, sep, unk, pad,
				r.metaBool("tokenizer.ggml.add_bos_token", false), r.metaBool("tokenizer.ggml.add_eos_token", true),
				r.metaBool("tokenizer.ggml.add_space_prefix", false),
				r.metaBool("tokenizer.ggml.remove_extra_whitespaces", false));
	}

	@Override
	public int[] encode(String text) {
		int[] body = tokenize(text);
		int n = body.length + (addBos ? 1 : 0) + (addEos ? 1 : 0);
		int[] out = new int[n];
		int at = 0;
		if (addBos)
			out[at++] = bosId;
		System.arraycopy(body, 0, out, at, body.length);
		if (addEos)
			out[n - 1] = eosId;
		return out;
	}

	@Override
	public int[] encodePair(String query, String document) {
		int[] q = tokenize(query);
		int[] d = tokenize(document);
		int[] out = new int[q.length + d.length + 4];
		out[0] = bosId;
		System.arraycopy(q, 0, out, 1, q.length);
		out[q.length + 1] = eosId;
		out[q.length + 2] = sepId;
		System.arraycopy(d, 0, out, q.length + 3, d.length);
		out[out.length - 1] = eosId;
		return out;
	}

	/** The pieces of {@code text}, no special tokens (package-visible for tests). */
	int[] tokenize(String text) {
		byte[] s = normalize(text.getBytes(StandardCharsets.UTF_8));
		int len = s.length;
		if (len == 0)
			return new int[0];
		int[] bestId = new int[len + 1];
		int[] bestFrom = new int[len + 1];
		double[] bestScore = new double[len + 1];
		Arrays.fill(bestScore, -Double.MAX_VALUE);
		bestScore[0] = 0;
		bestId[0] = unkId;
		for (int at = 0; at < len;) {
			int cp = Math.min(utf8Length(s[at]), len - at);
			double base = bestScore[at];
			int start = at;
			boolean[] whole = { false };
			pieceTrie.prefixes(s, at, len, (id, length) -> {
				if (length == cp)
					whole[0] = true;
				double score = base + (types[id] == USER_DEFINED ? 0.0 : scores[id]);
				int end = start + length;
				if (score > bestScore[end]) {
					bestScore[end] = score;
					bestId[end] = id;
					bestFrom[end] = start;
				}
			});
			if (!whole[0]) {
				double score = base + unknownScore;
				int end = at + cp;
				if (score > bestScore[end]) {
					bestScore[end] = score;
					bestId[end] = unkId;
					bestFrom[end] = at;
				}
			}
			at += cp;
		}
		int[] rev = new int[len];
		int n = 0;
		boolean prevUnknown = false;
		for (int at = len;;) {
			boolean unknown = bestId[at] == unkId;
			if (!(prevUnknown && unknown))
				rev[n++] = bestId[at];
			if (bestFrom[at] == 0)
				break;
			prevUnknown = unknown;
			at = bestFrom[at];
		}
		int[] out = new int[n];
		for (int i = 0; i < n; i++)
			out[i] = rev[n - 1 - i];
		return out;
	}

	/** Charsmap folding and space escaping, over UTF-8 bytes (package-visible for tests). */
	byte[] normalize(byte[] in) {
		ByteArrayOutputStream out = new ByteArrayOutputStream(in.length * 3 + 3);
		boolean spacePrepended = false;
		boolean inWord = false;
		for (int at = 0; at < in.length;) {
			byte[] chunk;
			int consumed;
			int user = userDefinedTrie.longestPrefix(in, at, in.length);
			PrecompiledCharsmap.Match m;
			if (user > 0) {
				chunk = Arrays.copyOfRange(in, at, at + user);
				consumed = user;
			} else if (charsmap != null && (m = charsmap.longestPrefix(in, at, in.length)) != null) {
				chunk = m.replacement();
				consumed = m.consumed();
			} else {
				consumed = validUtf8Length(in, at);
				chunk = consumed > 0 ? Arrays.copyOfRange(in, at, at + consumed) : REPLACEMENT;
				consumed = Math.max(consumed, 1);
			}
			for (byte c : chunk) {
				if (c != ' ') {
					if (!inWord) {
						inWord = true;
						if ((addSpacePrefix && !spacePrepended) || removeExtraWhitespaces) {
							out.writeBytes(SPACE);
							spacePrepended = true;
						}
					}
					out.write(c);
				} else {
					inWord = false;
					if (!removeExtraWhitespaces)
						out.writeBytes(SPACE);
				}
			}
			at += consumed;
		}
		return out.toByteArray();
	}

	/** Code units of the code point a lead byte starts, by its high nibble (a stray continuation byte counts 1). */
	static int utf8Length(byte lead) {
		int hi = (lead & 0xFF) >>> 4;
		return hi < 0xC ? 1 : hi < 0xE ? 2 : hi == 0xE ? 3 : 4;
	}

	/** Length of the well-formed UTF-8 code point at {@code at}, or 0 when it is not one. */
	static int validUtf8Length(byte[] s, int at) {
		int b = s[at] & 0xFF;
		int n;
		if (b < 0x80)
			return 1;
		else if ((b & 0xE0) == 0xC0)
			n = 2;
		else if ((b & 0xF0) == 0xE0)
			n = 3;
		else if ((b & 0xF8) == 0xF0)
			n = 4;
		else
			return 0;
		if (at + n > s.length)
			return 0;
		for (int i = 1; i < n; i++)
			if ((s[at + i] & 0xC0) != 0x80)
				return 0;
		return n;
	}

	@Override
	public String decode(int[] tokenIds) {
		StringBuilder sb = new StringBuilder();
		for (int id : tokenIds)
			sb.append(decodeToken(id));
		return sb.length() > 0 && sb.charAt(0) == ' ' ? sb.substring(1) : sb.toString();
	}

	/** A normal or user-defined piece decodes with {@code U+2581} as a space; control and unknown pieces decode empty. */
	@Override
	public String decodeToken(int tokenId) {
		if (tokenId < 0 || tokenId >= pieces.length || types[tokenId] == CONTROL || types[tokenId] == UNKNOWN)
			return "";
		return pieces[tokenId].replace('▁', ' ');
	}

	@Override
	public int bosTokenId() {
		return bosId;
	}

	@Override
	public int eosTokenId() {
		return eosId;
	}

	@Override
	public int padTokenId() {
		return padId;
	}

	@Override
	public int vocabSize() {
		return pieces.length;
	}

	@Override
	public String modelType() {
		return "t5";
	}

	@Override
	public boolean isReady() {
		return true;
	}
}
