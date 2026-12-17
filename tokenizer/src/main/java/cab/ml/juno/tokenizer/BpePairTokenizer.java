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

/**
 * The BERT pair form over a byte-level BPE vocabulary (a ModernBERT cross-encoder):
 * {@code [CLS] query [SEP] document [SEP]}, where {@code [CLS]} is the vocabulary's BOS and {@code [SEP]} its separator.
 * Each text is encoded alone by the file's BPE (its declared pre-tokenizer split), without the BOS the vocabulary adds
 * to a single text. Every token has type 0 (the model has no token-type table).
 */
public final class BpePairTokenizer implements PairTokenizer {

	private final GgufTokenizer tokenizer;
	private final int cls, sep;

	/**
	 * @param tokenizer the file's BPE tokenizer
	 * @param sep       {@code tokenizer.ggml.seperator_token_id} (the file's spelling), else its EOS
	 */
	public BpePairTokenizer(GgufTokenizer tokenizer, int sep) {
		this.tokenizer = tokenizer;
		this.cls = tokenizer.bosTokenId();
		this.sep = sep;
	}

	@Override
	public int[] encodePair(String query, String document) {
		int[] q = body(query), d = body(document);
		int[] out = new int[q.length + d.length + 3];
		out[0] = cls;
		System.arraycopy(q, 0, out, 1, q.length);
		out[q.length + 1] = sep;
		System.arraycopy(d, 0, out, q.length + 2, d.length);
		out[out.length - 1] = sep;
		return out;
	}

	/** One text's tokens without a leading BOS. */
	private int[] body(String text) {
		int[] ids = tokenizer.encode(text);
		return ids.length > 0 && ids[0] == cls ? java.util.Arrays.copyOfRange(ids, 1, ids.length) : ids;
	}

	@Override
	public int[] encode(String text) {
		return tokenizer.encode(text);
	}

	@Override
	public String decode(int[] tokenIds) {
		return tokenizer.decode(tokenIds);
	}

	@Override
	public String decodeToken(int tokenId) {
		return tokenizer.decodeToken(tokenId);
	}

	@Override
	public int bosTokenId() {
		return tokenizer.bosTokenId();
	}

	@Override
	public int eosTokenId() {
		return tokenizer.eosTokenId();
	}

	@Override
	public int padTokenId() {
		return tokenizer.padTokenId();
	}

	@Override
	public int vocabSize() {
		return tokenizer.vocabSize();
	}

	@Override
	public String modelType() {
		return tokenizer.modelType();
	}

	@Override
	public boolean isReady() {
		return tokenizer.isReady();
	}
}
