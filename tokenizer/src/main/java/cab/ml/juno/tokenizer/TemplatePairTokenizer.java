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
 * The pair form of a decoder reranker (Qwen3-Reranker): the file's rerank prompt template
 * ({@code tokenizer.chat_template.rerank}) with {@code {query}} and {@code {document}} filled in, tokenized whole, as
 * the model was trained to read it. Both markers are filled in one pass over the template, so a query that
 * contains the text {@code {document}} stays text. Special tokens written in the template ({@code <|im_start|>} and
 * the like) become their ids, as the wrapped tokenizer encodes them.
 */
public final class TemplatePairTokenizer implements PairTokenizer {

	static final String QUERY = "{query}", DOCUMENT = "{document}";

	private final Tokenizer tokenizer;
	private final String template;

	/**
	 * @throws IllegalArgumentException when the template lacks {@code {query}} or {@code {document}}
	 */
	public TemplatePairTokenizer(Tokenizer tokenizer, String template) {
		if (template == null || !template.contains(QUERY) || !template.contains(DOCUMENT))
			throw new IllegalArgumentException("A rerank template needs both " + QUERY + " and " + DOCUMENT);
		this.tokenizer = tokenizer;
		this.template = template;
	}

	/** The template with both markers filled, in one pass (package-visible for tests). */
	String fill(String query, String document) {
		StringBuilder sb = new StringBuilder(template.length() + query.length() + document.length());
		int at = 0;
		while (at < template.length()) {
			if (template.startsWith(QUERY, at)) {
				sb.append(query);
				at += QUERY.length();
			} else if (template.startsWith(DOCUMENT, at)) {
				sb.append(document);
				at += DOCUMENT.length();
			} else
				sb.append(template.charAt(at++));
		}
		return sb.toString();
	}

	@Override
	public int[] encodePair(String query, String document) {
		return tokenizer.encode(fill(query, document));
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
