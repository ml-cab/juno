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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

import cab.ml.juno.node.GgufReader;

/**
 * SentencePiece BPE tokenizer built entirely from GGUF metadata.
 *
 * No external tokenizer.model file required — everything lives in the GGUF.
 *
 * Reads: tokenizer.ggml.tokens String[] — vocab pieces (▁ = space prefix)
 * tokenizer.ggml.scores float[] — BPE merge scores (higher = preferred)
 * tokenizer.ggml.merges String[] — the merge order where no scores rank it; see {@link MergeOrder}
 * tokenizer.ggml.token_type int[] — 1=normal 2=unknown 3=control 6=byte
 * tokenizer.ggml.bos_token_id tokenizer.ggml.eos_token_id
 * tokenizer.ggml.pre String — the pre-tokenizer split a GPT-2 BPE vocabulary
 * was trained with; see {@link BpePreTokenizer}
 *
 * Encoding algorithm (SentencePiece BPE): 1. Prepend ▁ to the first word, ▁ to
 * each subsequent word (space normalisation) 2. Initialise: one symbol per
 * UTF-8 character (fall back to byte tokens for OOV) 3. Greedily merge the
 * adjacent pair that {@link MergeOrder} ranks highest until no merges remain
 *
 * Thread-safe after construction.
 */
public final class GgufTokenizer implements Tokenizer {

	private static final Logger log = Logger.getLogger(GgufTokenizer.class.getName());

	// U+2581 LOWER ONE EIGHTH BLOCK — SentencePiece's space prefix character
	private static final char SP = '\u2581';
	// U+0120 LATIN SMALL LETTER G WITH CEDILLA — BPE (GPT-2/Llama-3) space prefix
	private static final char GP = '\u0120';
	// U+010A LATIN CAPITAL LETTER C WITH DOT ABOVE — GPT-2 BPE newline (Ċ)
	private static final char NL = '\u010A';
	/** Values of {@code tokenizer.ggml.token_type} for pieces that are never made by merging. */
	private static final int UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4;

	private final String[] vocab; // token ID → piece string
	private final float[] scores; // token ID → BPE score
	private final int[] tokenTypes; // token ID → type
	private final Map<String, Integer> pieceToId;

	private final int bosId;
	private final int eosId;
	private final int padId;
	private final int unkId;
	/** When false, {@link #encode} does not prepend {@link #bosId} (per GGUF metadata). */
	private final boolean addBosToken;

	/**
	 * True for GPT-2/tiktoken BPE models (e.g. Llama 3+), false for SentencePiece
	 * BPE (Llama 1/2, TinyLlama, Mistral, Gemma, Phi-3).
	 *
	 * Determined by {@code tokenizer.ggml.model == "gpt2"} in GGUF metadata.
	 *
	 * Affects space normalisation in {@link #encode}: GPT-2 BPE represents a
	 * leading space as {@link #GP} (Ġ U+0120) at the start of each token, while
	 * SentencePiece uses {@link #SP} (▁ U+2581) as a word-boundary prefix with a
	 * mandatory leading ▁ before the first token.
	 */
	private final boolean isGpt2Bpe;

	/** Joined piece to rank, when the file's merges list and not its scores order the merges: see {@link MergeOrder}. */
	private final Map<String, Float> mergeRanks;

	/**
	 * The split declared by {@code tokenizer.ggml.pre}, or {@code null} when the
	 * file declares none and each segment is merged as a single run.
	 *
	 * <p>
	 * Non-null only for GPT-2 BPE vocabularies: see
	 * {@link #resolvePreTokenizer(GgufReader, boolean)}. When it is set,
	 * {@link #encode} merges each pre-token on its own so that no merge crosses a
	 * boundary the vocabulary was trained to respect.
	 */
	private final BpePreTokenizer preTokenizer;

	/**
	 * The pieces {@link #encode} cuts out of a text before BPE, so that control
	 * tokens like {@code <|begin_of_text|>}, {@code <|eot_id|>} etc. map to their
	 * single vocabulary IDs instead of being decomposed character by character.
	 *
	 * See {@link #isCutOutWhole} for the rule.
	 */
	private final SpecialPieces specialPieces;

	/** Vocabulary ids whose piece is a chat turn marker, computed once at load. */
	private final int[] chatTurnTokenIds;
	/** {@code <think>} and {@code </think>} ids, or empty: see {@link #reasoningTagIds()}. */
	private final int[] reasoningTagIds;

	// ── Factory ───────────────────────────────────────────────────────────────

	public static GgufTokenizer load(GgufReader r) {
		log.info("Loading tokenizer from GGUF metadata...");
		if ("bert".equals(r.metaString("tokenizer.ggml.model")))
			throw new IllegalArgumentException("This file declares a WordPiece vocabulary (tokenizer.ggml.model = bert); "
					+ "it is read by WordPieceTokenizer, never as SentencePiece, which would load and produce wrong ids");
		if ("t5".equals(r.metaString("tokenizer.ggml.model")))
			throw new IllegalArgumentException("This file declares a SentencePiece-Unigram vocabulary (tokenizer.ggml.model = t5); "
					+ "it is read by UnigramTokenizer, never as SentencePiece BPE, which would load and produce wrong ids");

		Object[] tokensRaw = (Object[]) r.meta("tokenizer.ggml.tokens");
		Object[] scoresRaw = (Object[]) r.meta("tokenizer.ggml.scores");
		Object[] typesRaw = (Object[]) r.meta("tokenizer.ggml.token_type");

		if (tokensRaw == null)
			throw new IllegalArgumentException("GGUF file has no tokenizer.ggml.tokens metadata");

		int V = tokensRaw.length;
		String[] vocab = new String[V];
		float[] scores = new float[V];
		int[] tokenTypes = new int[V];

		for (int i = 0; i < V; i++) {
			vocab[i] = (String) tokensRaw[i];
			scores[i] = scoresRaw != null ? ((Number) scoresRaw[i]).floatValue() : 0f;
			tokenTypes[i] = typesRaw != null ? ((Number) typesRaw[i]).intValue() : 1;
		}

		int bosId = (int) r.metaLong("tokenizer.ggml.bos_token_id", 1);
		int eosId = (int) r.metaLong("tokenizer.ggml.eos_token_id", 2);
		int padId = (int) r.metaLong("tokenizer.ggml.padding_token_id", 0);
		int unkId = (int) r.metaLong("tokenizer.ggml.unknown_token_id", 0);

		// Detect BPE variant: "gpt2" = Llama 3+ tiktoken/BPE, anything else (null,
		// "llama", "llama2") = SentencePiece BPE.
		String ggmlModel = r.metaString("tokenizer.ggml.model");
		boolean isGpt2Bpe = "gpt2".equals(ggmlModel);
		boolean addBosToken = metaBool(r, "tokenizer.ggml.add_bos_token", true);
		MergeOrder mergeOrder = MergeOrder.read(r, isGpt2Bpe);
		BpePreTokenizer preTokenizer = resolvePreTokenizer(r, isGpt2Bpe);

		log.info("Tokenizer loaded: vocabSize=" + V + " bos=" + bosId + " eos=" + eosId + " addBos=" + addBosToken
				+ " model=" + (ggmlModel != null ? ggmlModel : "llama(default)")
				+ " [" + describe(r, isGpt2Bpe, mergeOrder, preTokenizer) + "]");
		return new GgufTokenizer(vocab, scores, tokenTypes, bosId, eosId, padId, unkId, isGpt2Bpe, addBosToken,
				mergeOrder.ranks(), preTokenizer);
	}

	/**
	 * How this file's vocabulary is cut and merged, for {@code gguf-info}, or {@code null} when the file holds no
	 * vocabulary this class reads.
	 */
	public static String describe(GgufReader r) {
		String model = r.metaString("tokenizer.ggml.model");
		boolean gpt2 = "gpt2".equals(model);
		if (!gpt2 && !"llama".equals(model))
			return null;
		try {
			return describe(r, gpt2, MergeOrder.read(r, gpt2), resolvePreTokenizer(r, gpt2));
		} catch (UnsupportedPreTokenizerException e) {
			return e.getMessage();
		}
	}

	private static String describe(GgufReader r, boolean gpt2, MergeOrder order, BpePreTokenizer split) {
		if (gpt2)
			return "GPT-2 BPE, " + order.describe() + ", pre-split=" + (split != null ? split.typeName() : "none");
		return "SentencePiece, " + order.describe() + (metaBool(r, "tokenizer.ggml.add_space_prefix", true) ? ""
				: "; a text starts with the word-boundary mark although the file declares tokenizer.ggml.add_space_prefix = false");
	}

	/**
	 * The pre-tokenizer split this file declares, or {@code null} when no split
	 * applies and each segment is merged as one run.
	 *
	 * <p>
	 * The key governs BPE vocabularies only. A SentencePiece vocabulary carries no
	 * pre-tokenizer split — its word boundaries come from the {@code ▁} prefix —
	 * so the key is not consulted for one, and a SentencePiece file tokenizes
	 * exactly as it did before this key was read at all. A BPE file that declares no
	 * split may still have a known one, by its architecture.
	 *
	 * @throws IllegalArgumentException naming the type when a BPE file declares a
	 *                                  pre-tokenizer with no verified
	 *                                  implementation, rather than tokenizing it
	 *                                  under a split that was never checked for it
	 */
	private static BpePreTokenizer resolvePreTokenizer(GgufReader r, boolean isGpt2Bpe) {
		if (!isGpt2Bpe)
			return null;
		BpePreTokenizer pre = BpePreTokenizer.resolve(r.metaString("tokenizer.ggml.pre"),
				r.metaString("general.architecture"));
		if (pre == null)
			log.info("No pre-tokenizer split applies to this byte-level BPE vocabulary "
					+ "(tokenizer.ggml.pre is absent or 'default'): text is merged one segment at a time, "
					+ "so token boundaries can differ from the ones it was trained with.");
		return pre;
	}

	private static boolean metaBool(GgufReader r, String key, boolean def) {
		Object v = r.meta(key);
		return v instanceof Boolean b ? b : def;
	}

	private GgufTokenizer(String[] vocab, float[] scores, int[] tokenTypes, int bosId, int eosId, int padId,
			int unkId, boolean isGpt2Bpe, boolean addBosToken, Map<String, Float> mergeRanks,
			BpePreTokenizer preTokenizer) {
		this.preTokenizer = preTokenizer;
		this.vocab = vocab;
		this.scores = scores;
		this.tokenTypes = tokenTypes;
		this.bosId = bosId;
		this.eosId = eosId;
		this.padId = padId;
		this.unkId = unkId;
		this.isGpt2Bpe = isGpt2Bpe;
		this.mergeRanks = mergeRanks;
		this.addBosToken = addBosToken;

		pieceToId = new HashMap<>(vocab.length * 2);
		for (int i = 0; i < vocab.length; i++)
			pieceToId.put(vocab[i], i);

		boolean cutsWhitespace = preTokenizer != null && preTokenizer.cutsWhitespacePieces();
		List<String> specials = new ArrayList<>();
		for (int i = 0; i < vocab.length; i++)
			if (isCutOutWhole(vocab[i], tokenTypes[i], cutsWhitespace))
				specials.add(vocab[i]);
		this.specialPieces = new SpecialPieces(specials);

		GrowableTurnIds turnIds = new GrowableTurnIds(vocab.length);
		for (int i = 0; i < vocab.length; i++)
			if (ChatTurnMarkers.isTurnMarker(vocab[i]))
				turnIds.add(i);
		this.chatTurnTokenIds = turnIds.toArray();
		Integer open = pieceToId.get("<think>"), close = pieceToId.get("</think>");
		this.reasoningTagIds = open != null && close != null ? new int[] { open, close } : new int[0];
	}

	// ── Tokenizer interface ───────────────────────────────────────────────────

	@Override
	public int[] encode(String text) {
		if (text == null || text.isEmpty())
			return addBosToken ? new int[] { bosId } : new int[0];

		TokenizerEvent evt = new TokenizerEvent();
		evt.begin();

		// Both strategies first cut the raw text at special-token boundaries, so a
		// literal control string such as <|begin_of_text|> maps to its own vocab ID
		// instead of being decomposed character by character (which produced garbled
		// output on GPT-2 BPE chat templates before it was handled). They differ in
		// how far a BPE merge may reach: the whole segment, or one pre-token of the
		// split the file declares.
		List<Sym> syms = preTokenizer == null ? mergeWholeRuns(text) : mergePreTokens(text);

		// Prepend BOS when tokenizer.ggml.add_bos_token is true (default) and the
		// encoded text does not already begin with bosId. Phi-3 sets add_bos_token
		// false — prepending <s> shifts KV positions and causes garbage output.
		// GPT-2 BPE chat templates (e.g. Llama 3) inject <|begin_of_text|> as the
		// very first special token; prepending bosId again would produce a double-BOS
		// sequence that causes the model to emit EOS immediately on the first turn.
		boolean startsWithBos = !syms.isEmpty() && syms.get(0).id == bosId;
		int offset = (addBosToken && !startsWithBos) ? 1 : 0;
		int[] result = new int[syms.size() + offset];
		if (addBosToken && !startsWithBos)
			result[0] = bosId;
		for (int i = 0; i < syms.size(); i++)
			result[i + offset] = syms.get(i).id;

		evt.tokenizerType = "gguf";
		evt.operation = "encode";
		evt.inputLength = text.length();
		evt.outputLength = result.length;
		evt.commit();

		return result;
	}

	/**
	 * Symbols for the whole text, merged as one run — the behaviour of every file
	 * that declares no pre-tokenizer split.
	 *
	 * <p>
	 * Special-token symbols survive the merge loop because the string formed by
	 * joining one to its neighbour is not in the vocabulary, so the pair scores
	 * {@link Float#NEGATIVE_INFINITY}.
	 */
	private List<Sym> mergeWholeRuns(String text) {
		List<Sym> syms = symbols(text);
		QueuedMerges.run(syms, this::join);
		return syms;
	}

	/** The whole text before any merge: a symbol per special token and per character of what lies between them. */
	List<Sym> symbols(String text) {
		List<Sym> syms = new ArrayList<>();
		for (String segment : specialPieces.cut(text)) {
			if (specialPieces.contains(segment))
				syms.add(specialSym(segment));
			else
				appendPlainSymbols(segment, syms);
		}
		return syms;
	}

	/**
	 * Symbols for the whole text with each pre-token merged on its own, so that no
	 * merge crosses a boundary the vocabulary was trained to respect.
	 *
	 * <p>
	 * A special token is its own group as well: it is already one vocabulary ID,
	 * and the declared split describes plain text only.
	 */
	private List<Sym> mergePreTokens(String text) {
		List<Sym> out = new ArrayList<>();
		List<Sym> group = new ArrayList<>();
		for (String segment : specialPieces.cut(text)) {
			if (specialPieces.contains(segment)) {
				out.add(specialSym(segment));
				continue;
			}
			for (String preToken : preTokenizer.split(preTokenizer.normalize(segment))) {
				appendPlainSymbols(preToken, group);
				mergeInPlace(group);
				out.addAll(group);
				group.clear();
			}
		}
		return out;
	}

	private Sym specialSym(String piece) {
		// Emit the control token directly — no BPE, no normalisation.
		int id = pieceToId.get(piece);
		return new Sym(piece, id, scores[id]);
	}

	/**
	 * Appends one symbol per character of a plain-text run: GPT-2 BPE maps UTF-8
	 * bytes to their byte-to-unicode characters, SentencePiece prefixes the run
	 * with {@code ▁} and marks each space the same way. The prefix does not follow
	 * {@code tokenizer.ggml.add_space_prefix}: the files that declare it false are
	 * conversions of models whose own tokenizer adds it.
	 */
	private void appendPlainSymbols(String segment, List<Sym> syms) {
		String normalised = isGpt2Bpe
				? Gpt2ByteCodec.textToBpeChars(segment)
				: SP + segment.replace(' ', SP);

		for (int cp : (Iterable<Integer>) normalised.codePoints()::iterator) {
			String piece = new String(Character.toChars(cp));
			Integer id = pieceToId.get(piece);
			if (id == null) {
				if (isGpt2Bpe) {
					syms.add(new Sym(piece, unkId, scores[unkId < scores.length ? unkId : 0]));
					continue;
				}
				// SentencePiece OOV: fall back to byte tokens <0xHH>
				byte[] bytes = piece.getBytes(StandardCharsets.UTF_8);
				for (byte b : bytes) {
					String byteKey = String.format("<0x%02X>", b & 0xFF);
					id = pieceToId.getOrDefault(byteKey, unkId);
					syms.add(new Sym(byteKey, id, scores[id < scores.length ? id : 0]));
				}
				continue;
			}
			syms.add(new Sym(piece, id, scores[id]));
		}
	}

	/** The symbol {@code piece} is when two neighbours make it, with the score that ranks the merge, or {@code null}. */
	Sym join(String piece) {
		Integer id = pieceToId.get(piece);
		float score = scorePair(piece, id);
		return id == null || score == Float.NEGATIVE_INFINITY ? null : new Sym(piece, id, score);
	}

	/**
	 * BPE merges of one pre-token: repeatedly replace the adjacent pair with the highest score until no pair in
	 * {@code syms} is in the vocabulary. The rescan is quadratic, which a pre-token is too short to show; a whole text
	 * goes through {@link QueuedMerges}.
	 */
	private void mergeInPlace(List<Sym> syms) {
		boolean merged = true;
		while (merged && syms.size() > 1) {
			merged = false;
			int bestIdx = -1;
			float bestScore = Float.NEGATIVE_INFINITY;
			int bestId = -1;

			for (int i = 0; i < syms.size() - 1; i++) {
				String pair = syms.get(i).piece + syms.get(i + 1).piece;
				Integer id = pieceToId.get(pair);
				float pairScore = scorePair(pair, id);
				if (id != null && pairScore > bestScore) {
					bestScore = pairScore;
					bestIdx = i;
					bestId = id;
				}
			}

			if (bestIdx >= 0) {
				String mergedPiece = syms.get(bestIdx).piece + syms.get(bestIdx + 1).piece;
				syms.set(bestIdx, new Sym(mergedPiece, bestId, bestScore));
				syms.remove(bestIdx + 1);
				merged = true;
			}
		}
	}

	private float scorePair(String pair, Integer mergedId) {
		Float mergeRank = mergeRanks.get(pair);
		if (mergeRank != null)
			return mergeRank;
		if (mergedId != null && mergedId < scores.length)
			return scores[mergedId];
		return Float.NEGATIVE_INFINITY;
	}

	private static boolean isQwenThinkingMarker(String piece) {
		return "<think>".equals(piece) || "</think>".equals(piece);
	}

	/**
	 * Plain angle-bracket chat-turn-boundary pieces that {@link ChatTemplate} and
	 * {@code ChatTrainingFormats} (in {@code juno-player}) embed literally inside
	 * formatted prompt text: TinyLlama/Zephyr/Mistral {@code </s>}, its {@code <s>}
	 * counterpart, and Gemma's {@code <start_of_turn>}/{@code <end_of_turn>}.
	 *
	 * <p>These must keep the pre-vision-merge (#66) SentencePiece BPE-split
	 * behaviour rather than the generic single-token-per-{@code <...>} rule below.
	 * {@link cab.ml.juno.player.LoraTrainingSequences} (juno-player) computes
	 * completion-only loss masks by separately encoding a prompt prefix and the
	 * prefix-plus-completion text, then diffing token counts; making these pieces
	 * atomic changes how many tokens the embedded {@code </s>} contributes and
	 * shifts the supervised positions, so LoRA adapters trained on release-0.1.2
	 * converge without ever learning the answer tokens (see release-0.1.2 tokenizer
	 * regression report, TinyLlama {@code /train-qa} reproduction).
	 */
	private static final Set<String> CHAT_BOUNDARY_PIECES = Set.of("<s>", "</s>", "<start_of_turn>",
			"<end_of_turn>");

	/**
	 * Unknown and user-defined pieces that look like a marker and are emitted as a
	 * single vocab ID (not BPE-split).
	 *
	 * <p>Three families are recognised:
	 * <ul>
	 *   <li>{@code <|...|>} — Llama 3+, Qwen2, Phi-3 chat control tokens.</li>
	 *   <li>Qwen3 thinking markers ({@code <think>}, {@code </think>}).</li>
	 *   <li>Vision/media placeholder tokens: {@code <image>}, {@code <video>},
	 *       {@code <audio>}, {@code <pad>}, etc. These are added as type-3
	 *       (control) tokens by multimodal models such as moondream2, LLaVA,
	 *       and SmolVLM, and as type-4 ones by others. This guard
	 *       ensures the piece matches a well-formed angle-bracket identifier
	 *       rather than a BPE merge artefact or a byte token ({@code <0xHH>}).
	 *   </li>
	 * </ul>
	 *
	 * <p>{@link #CHAT_BOUNDARY_PIECES} is excluded from the vision/media family
	 * below so chat-turn-boundary tokens keep encoding the way they did before
	 * the vision merge.
	 */
	private static boolean isAtomicSpecialPiece(String piece) {
		// <|...|> family
		if (piece.startsWith("<|") && piece.endsWith("|>")) return true;
		// Qwen3 thinking markers
		if (isQwenThinkingMarker(piece)) return true;
		// Chat-turn-boundary tokens keep their pre-vision-merge tokenization.
		if (CHAT_BOUNDARY_PIECES.contains(piece)) return false;
		// Vision/media placeholder tokens: <image>, <video>, <audio>, <pad>, etc.
		// <0xHH> byte tokens are excluded by the "0x" prefix check.
		// <|...|> is already handled above and excluded here by the "|" check.
		if (piece.length() >= 3 && piece.startsWith("<") && piece.endsWith(">")) {
			String inner = piece.substring(1, piece.length() - 1);
			if (!inner.isEmpty() && !inner.contains("|") && !inner.contains(" ")
					&& !inner.contains("\n") && !inner.startsWith("0x"))
				return true;
		}
		return false;
	}

	/**
	 * Whether a piece written in a text is the token itself, and not characters to merge.
	 *
	 * <p>A control piece is, whatever it looks like ({@code [PAD]}, {@code [INST]}): the file says so. An unknown or a
	 * user-defined piece is when it looks like a marker ({@link #isAtomicSpecialPiece}), and a user-defined run of spaces
	 * or tabs when the vocabulary's split asks for it ({@link BpePreTokenizer#cutsWhitespacePieces}).
	 * {@link #CHAT_BOUNDARY_PIECES} never are.
	 */
	private static boolean isCutOutWhole(String piece, int tokenType, boolean cutsWhitespace) {
		if (piece.isEmpty() || CHAT_BOUNDARY_PIECES.contains(piece))
			return false;
		return switch (tokenType) {
		case CONTROL -> true;
		case UNKNOWN -> isAtomicSpecialPiece(piece);
		case USER_DEFINED -> isAtomicSpecialPiece(piece) || cutsWhitespace && piece.isBlank();
		default -> false;
		};
	}

	private static boolean isEogVocabPiece(String piece) {
		return ChatTurnMarkers.isTurnEnd(piece);
	}

	@Override
	public String decode(int[] tokenIds) {
		TokenizerEvent evt = new TokenizerEvent();
		evt.begin();
		String result;
		if (isGpt2Bpe) {
			ByteArrayOutputStream bytes = new ByteArrayOutputStream();
			for (int id : tokenIds) {
				String raw = vocabPieceForDecode(id);
				if (!raw.isEmpty())
					Gpt2ByteCodec.appendPieceBytes(raw, bytes);
			}
			result = Gpt2ByteCodec.decodeBytes(bytes.toByteArray());
			if (result.startsWith(" "))
				result = result.substring(1);
		} else {
			StringBuilder sb = new StringBuilder();
			for (int id : tokenIds)
				sb.append(decodeToken(id));
			result = sb.toString();
			result = result.startsWith(" ") ? result.substring(1) : result;
		}
		evt.tokenizerType = "gguf";
		evt.operation = "decode";
		evt.inputLength = tokenIds.length;
		evt.outputLength = result.length();
		evt.commit();
		return result;
	}

	@Override
	public StreamContext openStreamContext() {
		if (!isGpt2Bpe)
			return Tokenizer.super.openStreamContext();
		Gpt2ByteCodec.Stream stream = new Gpt2ByteCodec.Stream();
		return new StreamContext() {
			@Override
			public String append(int tokenId) {
				String raw = vocabPieceForDecode(tokenId);
				return raw.isEmpty() ? "" : stream.appendPiece(raw);
			}

			@Override
			public String flush() {
				return stream.flush();
			}
		};
	}

	@Override
	public String decodeToken(int tokenId) {
		TokenizerEvent evt = new TokenizerEvent();
		evt.begin();
		String piece;
		if (tokenId < 0 || tokenId >= vocab.length) {
			piece = "";
		} else {
			String raw = vocabPieceForDecode(tokenId);
			if (raw.isEmpty()) {
				piece = "";
			} else if (isGpt2Bpe) {
				ByteArrayOutputStream bytes = new ByteArrayOutputStream();
				Gpt2ByteCodec.appendPieceBytes(raw, bytes);
				piece = Gpt2ByteCodec.decodeBytes(bytes.toByteArray());
			} else {
				if (raw.matches("<0x[0-9A-Fa-f]{2}>")) {
					int b = Integer.parseInt(raw.substring(3, 5), 16);
					piece = new String(new byte[] { (byte) b }, StandardCharsets.UTF_8);
				} else {
					piece = raw.replace(SP, ' ').replace(GP, ' ').replace('Ċ', '\n');
				}
			}
		}
		evt.tokenizerType = "gguf";
		evt.operation = "decodeToken";
		evt.inputLength = 1;
		evt.outputLength = piece.length();
		evt.commit();
		return piece;
	}

	/** Vocab piece for decode, or empty for silent control / think tokens. */
	private String vocabPieceForDecode(int tokenId) {
		if (tokenId < 0 || tokenId >= vocab.length)
			return "";
		int type = tokenId < tokenTypes.length ? tokenTypes[tokenId] : 1;
		String raw = vocab[tokenId];
		if (type == 3 && isEogVocabPiece(raw))
			return raw;
		if (type == 3 || tokenId == bosId || tokenId == eosId)
			return "";
		if (isQwenThinkingMarker(raw))
			return "";
		return raw;
	}

	/**
	 * Vocabulary ids whose piece is a chat turn marker — see
	 * {@link ChatTurnMarkers}. A model emitting one has ended its turn, whether by
	 * closing it or by opening the next speaker's, and generation must stop there.
	 *
	 * <p>
	 * Checking by id is what catches the role headers that are control tokens:
	 * {@code decodeToken} renders those as the empty string (they are prompt
	 * scaffolding, not content), so a filter watching the decoded text never sees
	 * them and generation would run to the token limit.
	 */
	@Override
	public int[] chatTurnTokenIds() {
		return chatTurnTokenIds.clone();
	}

	@Override
	public int[] reasoningTagIds() {
		return reasoningTagIds.clone();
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
		return vocab.length;
	}

	@Override
	public String modelType() {
		return "llama";
	}

	@Override
	public boolean isReady() {
		return true;
	}

	// ── Inner types ───────────────────────────────────────────────────────────

	record Sym(String piece, int id, float score) {
	}

	/** Collects the turn-marker ids found while scanning the vocabulary once. */
	private static final class GrowableTurnIds {
		private int[] ids;
		private int size;

		GrowableTurnIds(int vocabSize) {
			ids = new int[Math.min(16, Math.max(1, vocabSize))];
		}

		void add(int id) {
			if (size == ids.length)
				ids = Arrays.copyOf(ids, size * 2);
			ids[size++] = id;
		}

		int[] toArray() {
			return Arrays.copyOf(ids, size);
		}
	}
}
