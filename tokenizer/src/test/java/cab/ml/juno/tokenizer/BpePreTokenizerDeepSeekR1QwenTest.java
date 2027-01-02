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

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * The {@code deepseek-r1-qwen} pre-tokenizer of the DeepSeek-R1-Distill-Qwen files.
 *
 * <p>
 * The reference is the published {@code tokenizer.json} of DeepSeek-R1-Distill-Qwen-7B: its normalizer is {@code NFC},
 * its pre-tokenizer a {@code Split} (the expression below, copied verbatim, pieces isolated) followed by a
 * {@code ByteLevel} that runs no expression of its own. The vocabulary and merges are those of Qwen2.5, whose published
 * tokenizer declares the same normalizer and split. The token ids the whole pipeline gives are held in the token-id
 * fixtures ({@code TokenIdParityLiveTest}, vocabulary {@code r1-distill-qwen}).
 */
@DisplayName("BpePreTokenizer: deepseek-r1-qwen against the published split")
class BpePreTokenizerDeepSeekR1QwenTest {

	/** {@code pre_tokenizer.pretokenizers[0].pattern.Regex} of the published tokenizer.json. */
	private static final Pattern PUBLISHED = Pattern.compile(
			"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
			Pattern.UNICODE_CHARACTER_CLASS);

	static Stream<String> texts() {
		return Stream.of(
				"The quick brown fox jumps over the lazy dog.",
				"1234567890",
				"pi is 3.14159, e is 2.71828",
				"I'LL say it's what we'd've done",
				"\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002",
				"\u6570\u5b66 2024 \u5e74 math",
				"def f(x):\n    return x ** 2\n",
				"if (a && b || !c) { return; }",
				"    four leading spaces",
				"trailing spaces   ",
				"line one\n\nline two\r\nline three",
				"wait!!! what??? ...",
				"{\"key\": [1, 2, 3], \"ok\": true}",
				"a\tb\t\tc",
				"mixed\u00a0non\u2003breaking spaces",
				"x=y+z*(w-1)/2",
				"<think>\nLet me reason.\n</think>\n\nThe answer is 42.",
				"\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440",
				"caf\u00e9 na\u00efve r\u00e9sum\u00e9",
				"end.\nNext");
	}

	private static List<String> published(String text) {
		List<String> out = new ArrayList<>();
		Matcher m = PUBLISHED.matcher(text);
		int end = 0;
		while (m.find()) {
			assertThat(m.start()).as("the published split covers every character").isEqualTo(end);
			out.add(m.group());
			end = m.end();
		}
		assertThat(end).isEqualTo(text.length());
		return out;
	}

	@ParameterizedTest
	@MethodSource("texts")
	@DisplayName("splits as the published expression does")
	void splitsAsPublished(String text) {
		assertThat(BpePreTokenizer.resolve("deepseek-r1-qwen").split(text)).containsExactlyElementsOf(published(text));
	}

	@Test
	@DisplayName("resolves by its declared name and names itself")
	void resolvesAndNamesItself() {
		assertThat(BpePreTokenizer.resolve("deepseek-r1-qwen").typeName()).isEqualTo("deepseek-r1-qwen");
		assertThat(BpePreTokenizer.resolve("DeepSeek-R1-Qwen").typeName()).isEqualTo("deepseek-r1-qwen");
	}

	@Test
	@DisplayName("puts plain text in normal form C first, as the published normalizer does")
	void normalizesToNfc() {
		String decomposed = "Cafe\u0301 nai\u0308ve";
		assertThat(BpePreTokenizer.resolve("deepseek-r1-qwen").normalize(decomposed)).isEqualTo("Caf\u00e9 na\u00efve");
		assertThat(BpePreTokenizer.resolve("qwen2").normalize(decomposed))
				.as("Qwen2.5 and Qwen3 publish the same normalizer").isEqualTo("Caf\u00e9 na\u00efve");
		assertThat(BpePreTokenizer.resolve("llama-bpe").normalize(decomposed))
				.as("Llama 3 publishes no normalizer").isEqualTo(decomposed);
	}
}
