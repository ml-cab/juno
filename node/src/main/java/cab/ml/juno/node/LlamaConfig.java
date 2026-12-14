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

import cab.ml.juno.registry.QuantizationType;

/**
 * LLaMA-family model configuration extracted from GGUF metadata.
 *
 * Supports LLaMA 2, LLaMA 3, Mistral, TinyLlama, and any model that uses the
 * standard llm.* or llama.* GGUF metadata keys.
 *
 * Usage: GgufReader reader = GgufReader.open(path); LlamaConfig cfg =
 * LlamaConfig.from(reader); System.out.println(cfg);
 */
public record LlamaConfig(int hiddenDim, // embedding / residual stream dimension
		int numLayers, // total transformer layers
		int numHeads, // number of query heads
		int numKvHeads, // number of KV heads (GQA — may differ from numHeads)
		int headDim, // dimension per head = hiddenDim / numHeads
		int intermediateSize, // FFN hidden dimension (SwiGLU gate/up projection width)
		int vocabSize, // vocabulary size
		float rmsNormEps, // RMS normalisation epsilon
		float ropeTheta, // RoPE base frequency
		String architecture // e.g. "llama"
) {

	/**
	 * Extract config from an open GgufReader. Reads standard GGUF metadata keys in
	 * priority order, falling back to the reference implementation's legacy keys for older files.
	 *
	 * <h3>Vocab size — why we read from the tokenizer, not the architecture</h3>
	 * Some models (notably the Phi-3 family) store only the <em>base</em>
	 * vocabulary count in the architecture metadata key
	 * ({@code phi3.vocab_size = 32000}) while the actual tokenizer includes
	 * additional special tokens that push the true count higher
	 * ({@code tokenizer.ggml.tokens} array length = 32064 for phi-3.5-mini). The
	 * EOS token for phi-3.5-mini is ID 32000 — which sits exactly at the boundary
	 * of the arch vocab and is unreachable if we size the output projection to only
	 * 32000 rows. We therefore use {@code tokenizer.ggml.tokens} array length as
	 * the authoritative vocab size whenever it is larger than the arch metadata
	 * value.
	 */
	public static LlamaConfig from(GgufReader r) {

		// Architecture prefix (llama, mistral, gemma, phi, …)
		String arch = r.metaString("general.architecture");
		if (arch == null)
			arch = "llama";
		String p = arch + ".";

		int hiddenDim = r.metaInt(p + "embedding_length", r.metaInt("llama.embedding_length", 2048));
		int numLayers = r.metaInt(p + "block_count", r.metaInt("llama.block_count", 22));
		int numHeads = r.metaInt(p + "attention.head_count", r.metaInt("llama.attention.head_count", 32));
		int numKvHeads = r.metaInt(p + "attention.head_count_kv", r.metaInt("llama.attention.head_count_kv", numHeads));

		// ── Vocab size: arch metadata vs. actual tokenizer count ──────────────
		// phi3.vocab_size (and equivalents for other arch prefixes) counts only the
		// base vocabulary. tokenizer.ggml.tokens is the complete list including all
		// special tokens added by the model author. We take the larger value so that
		// the output projection covers every token the tokenizer can produce.
		int archVocabSize = r.metaInt(p + "vocab_size", r.metaInt("llama.vocab_size", 32000));
		int tokenizerVocabSize = tokenizerTokenCount(r);
		int vocabSize = Math.max(archVocabSize, tokenizerVocabSize);

		int intermediateSize = r.metaInt(p + "feed_forward_length", r.metaInt("llama.feed_forward_length",
				// TinyLlama default 5632 (hidden 2048 * 2.75)
				hiddenDim * 11 / 4));
		float rmsNormEps = r.metaFloat(p + "attention.layer_norm_rms_epsilon",
				r.metaFloat("llama.attention.layer_norm_rms_epsilon", 1e-5f));
		float ropeTheta = r.metaFloat(p + "rope.freq_base", r.metaFloat("llama.rope.freq_base", 10000.0f));

		int headDim = hiddenDim / numHeads;

		return new LlamaConfig(hiddenDim, numLayers, numHeads, numKvHeads, headDim, intermediateSize, vocabSize,
				rmsNormEps, ropeTheta, arch);
	}

	/**
	 * Returns the number of tokens in {@code tokenizer.ggml.tokens}, or 0 if the
	 * key is absent. This is the authoritative vocab count for models that add
	 * special tokens beyond their declared {@code arch.vocab_size}.
	 */
	private static int tokenizerTokenCount(GgufReader r) {
		Object v = r.meta("tokenizer.ggml.tokens");
		return (v instanceof Object[] arr) ? arr.length : 0;
	}

	/**
	 * Build a synthetic {@link LlamaConfig} for unit tests — no GGUF file needed.
	 * Uses typical default values for rmsNormEps and ropeTheta.
	 */
	static LlamaConfig synthetic(int vocabSize, int hiddenDim,
			int numHeads, int numKvHeads, int numLayers) {
		int headDim           = hiddenDim / numHeads;
		int intermediateSize  = hiddenDim * 4;           // rough default
		float rmsNormEps      = 1e-5f;
		float ropeTheta       = 10_000f;
		String architecture   = "llama";
		return new LlamaConfig(hiddenDim, numLayers, numHeads, numKvHeads,
				headDim, intermediateSize, vocabSize, rmsNormEps, ropeTheta, architecture);
	}

	/** Grouped-query attention ratio: how many Q-heads share each KV head. */
	public int gqaRatio() {
		return numHeads / numKvHeads;
	}

	/** KV dimension per head (same as headDim for standard models). */
	public int kvDim() {
		return numKvHeads * headDim;
	}

	/**
	 * Detect the model's quantization type from GGUF metadata and, as a fallback,
	 * from the filename.
	 *
	 * <p>GGUF stores {@code general.file_type} as a uint32 naming the file's
	 * quantization mix; see {@link #fromFileType}. If it is absent (older GGUF
	 * files) or names no mix this method knows, the method falls back to substring
	 * matching on the filename.
	 *
	 * @param reader   open GgufReader for the model file
	 * @param filename the bare filename (e.g. "TinyLlama.Q4_K_M.gguf") used as
	 *                 fallback when the GGUF metadata key is absent
	 * @return the best matching {@link QuantizationType}; never null
	 */
	public static QuantizationType detectQuantization(GgufReader reader, String filename) {
		return fromFileType(reader.metaInt("general.file_type", -1), filename);
	}

	/**
	 * The {@link QuantizationType} of a {@code general.file_type} value. A mix is
	 * named by the block type most of its matrices use: the S, M and L mixes of a
	 * K-quant share one name, the IQ2_S mix stores IQ2_XS, the IQ2_M mix IQ2_S, and
	 * the IQ3_XS and IQ3_M mixes IQ3_S. Note that the file-type numbers are not the
	 * tensor-type numbers: BF16 is file type 32 and tensor type 30, and file type
	 * 30 is the IQ4_XS mix.
	 *
	 * @param fileType {@code general.file_type}, or a negative value when absent
	 * @param filename the bare filename, matched when {@code fileType} is absent
	 *                 or unknown
	 */
	public static QuantizationType fromFileType(int fileType, String filename) {
		return switch (fileType) {
			case  0 -> QuantizationType.FP32;
			case  1 -> QuantizationType.FP16;
			case  2 -> QuantizationType.Q4_0;
			case  3 -> QuantizationType.Q4_1;
			case  7 -> QuantizationType.Q8_0;
			case  8 -> QuantizationType.Q5_0;
			case  9 -> QuantizationType.Q5_1;
			case 10, 21 -> QuantizationType.Q2_K;      // Q2_K / Q2_K_S
			case 11, 12, 13 -> QuantizationType.Q3_K;  // Q3_K_S / Q3_K_M / Q3_K_L
			case 14, 15 -> QuantizationType.Q4_K_M;    // Q4_K_S / Q4_K_M
			case 16, 17 -> QuantizationType.Q5_K_M;    // Q5_K_S / Q5_K_M
			case 18 -> QuantizationType.Q6_K;
			case 19 -> QuantizationType.IQ2_XXS;
			case 20, 28 -> QuantizationType.IQ2_XS;    // IQ2_XS / IQ2_S mix
			case 22, 26, 27 -> QuantizationType.IQ3_S; // IQ3_XS mix / IQ3_S / IQ3_M mix
			case 23 -> QuantizationType.IQ3_XXS;
			case 24 -> QuantizationType.IQ1_S;
			case 25 -> QuantizationType.IQ4_NL;
			case 29 -> QuantizationType.IQ2_S;         // IQ2_M mix
			case 30 -> QuantizationType.IQ4_XS;
			case 31 -> QuantizationType.IQ1_M;
			case 32 -> QuantizationType.BF16;
			default -> fromFilename(filename);
		};
	}

	/**
	 * Derive {@link QuantizationType} from filename substrings.
	 * Checked in specificity order — longer tokens before shorter ones so
	 * "Q4_K_M" matches before "Q4_0", "Q5_K_M" before "Q5_K", "IQ2_XXS" before
	 * "IQ2_XS", etc.
	 */
	public static QuantizationType fromFilename(String filename) {
		if (filename == null) return QuantizationType.Q4_K_M;
		String u = filename.toUpperCase();
		if (u.contains("IQ1_S"))   return QuantizationType.IQ1_S;
		if (u.contains("IQ1_M"))   return QuantizationType.IQ1_M;
		if (u.contains("IQ2_XXS")) return QuantizationType.IQ2_XXS;
		if (u.contains("IQ2_XS"))  return QuantizationType.IQ2_XS;
		if (u.contains("IQ2_S"))   return QuantizationType.IQ2_XS;
		if (u.contains("IQ2_M"))   return QuantizationType.IQ2_S;
		if (u.contains("IQ3_XXS")) return QuantizationType.IQ3_XXS;
		if (u.contains("IQ3_"))    return QuantizationType.IQ3_S;
		if (u.contains("IQ4_NL"))  return QuantizationType.IQ4_NL;
		if (u.contains("IQ4_XS"))  return QuantizationType.IQ4_XS;
		if (u.contains("Q2_K"))   return QuantizationType.Q2_K;
		if (u.contains("Q3_K"))   return QuantizationType.Q3_K;
		if (u.contains("Q4_K_M"))  return QuantizationType.Q4_K_M;
		if (u.contains("Q5_K_M"))  return QuantizationType.Q5_K_M;
		if (u.contains("Q6_K"))    return QuantizationType.Q6_K;
		if (u.contains("Q8_0"))    return QuantizationType.Q8_0;
		if (u.contains("Q4_0"))    return QuantizationType.Q4_0;
		if (u.contains("Q4_1"))    return QuantizationType.Q4_1;
		if (u.contains("Q5_0"))    return QuantizationType.Q5_0;
		if (u.contains("Q5_1"))    return QuantizationType.Q5_1;
		if (u.contains("BF16"))    return QuantizationType.BF16;
		if (u.contains("FP16") || u.contains("F16")) return QuantizationType.FP16;
		if (u.contains("FP32") || u.contains("F32")) return QuantizationType.FP32;
		return QuantizationType.Q4_K_M;   // safe default for unknown files
	}

	@Override
	public String toString() {
		return String.format(
				"LlamaConfig{arch=%s hidden=%d layers=%d heads=%d kvHeads=%d headDim=%d"
						+ " ffn=%d vocab=%d eps=%.1e ropeTheta=%.0f}",
				architecture, hiddenDim, numLayers, numHeads, numKvHeads, headDim, intermediateSize, vocabSize,
				rmsNormEps, ropeTheta);
	}
}