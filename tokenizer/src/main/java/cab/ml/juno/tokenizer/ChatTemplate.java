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

import java.util.List;
import java.util.Map;

/**
 * Formats a list of ChatMessages into a single prompt string in the format
 * expected by a specific model family.
 *
 * Each model family has different special tokens and structure. Templates are
 * stateless — one instance shared across all requests.
 *
 * Supported families: llama3
 * <|begin_of_text|><|start_header_id|>...<|end_header_id|>\n\n...<|eot_id|>
 * mistral [INST] ... [/INST] gemma
 * <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n chatml
 * <|im_start|>role\n...<|im_end|>\n (default fallback for unknown models)
 */
public interface ChatTemplate {

	/**
	 * Format a list of messages into a model-ready prompt string. The returned
	 * string is passed directly to Tokenizer.encode().
	 */
	String format(List<ChatMessage> messages);

	/** Model family key this template applies to. */
	String modelType();

	// ── Built-in implementations ─────────────────────────────────────────────

	/**
	 * LLaMA 3 chat template. <|begin_of_text|>
	 * <|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>
	 * <|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>
	 * <|start_header_id|>assistant<|end_header_id|>\n\n
	 */
	static ChatTemplate llama3() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				sb.append("<|begin_of_text|>");
				for (ChatMessage msg : messages) {
					sb.append("<|start_header_id|>").append(msg.role()).append("<|end_header_id|>\n\n")
							.append(msg.content()).append("<|eot_id|>");
				}
				sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n");
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "llama3";
			}
		};
	}

	/**
	 * Mistral chat template. [INST] {user} [/INST] {assistant}</s>[INST] ... System
	 * message prepended to first user turn.
	 */
	static ChatTemplate mistral() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				String pendingSystem = null;
				for (ChatMessage msg : messages) {
					switch (msg.role()) {
					case "system" -> pendingSystem = msg.content();
					case "user" -> {
						sb.append("[INST] ");
						if (pendingSystem != null) {
							sb.append(pendingSystem).append("\n\n");
							pendingSystem = null;
						}
						sb.append(msg.content()).append(" [/INST]");
					}
					case "assistant" -> sb.append(" ").append(msg.content()).append("</s>");
					}
				}
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "mistral";
			}
		};
	}

	/**
	 * Gemma chat template. <start_of_turn>user\n{user}<end_of_turn>\n
	 * <start_of_turn>model\n{assistant}<end_of_turn>\n <start_of_turn>model\n
	 */
	static ChatTemplate gemma() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				for (ChatMessage msg : messages) {
					String role = msg.isAssistant() ? "model" : msg.role();
					sb.append("<start_of_turn>").append(role).append("\n").append(msg.content())
							.append("<end_of_turn>\n");
				}
				sb.append("<start_of_turn>model\n");
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "gemma";
			}
		};
	}

	/**
	 * TinyLlama / Zephyr chat template.
	 * <|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n
	 *
	 * TinyLlama-1.1B-Chat-v1.0 is fine-tuned with this exact format. Using any
	 * other template (e.g. ChatML) sends tokens the model has never seen and
	 * produces complete garbage output.
	 */
	static ChatTemplate tinyllama() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				for (ChatMessage msg : messages) {
					String tag = switch (msg.role()) {
					case "assistant" -> "<|assistant|>";
					case "system" -> "<|system|>";
					default -> "<|user|>";
					};
					sb.append(tag).append("\n").append(msg.content()).append("</s>\n");
				}
				sb.append("<|assistant|>\n");
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "tinyllama";
			}
		};
	}

	/**
	 * Qwen3 ChatML with {@code enable_thinking=false} — appends an empty closed
	 * {@code <think>} block on every assistant turn so the model skips
	 * chain-of-thought and replies directly (matches the HuggingFace and reference-implementation Qwen3
	 * template behaviour).
	 */
	static ChatTemplate qwen3() {
		return new ChatTemplate() {
			private static final String IM_END = "<|" + "im_end|>";
			private static final String THINK_OPEN = "<think>";
			private static final String THINK_CLOSE = "</think>";
			/** enable_thinking=false — empty closed think block before assistant text. */
			private static final String THINK_OFF = THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n";

			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				for (ChatMessage msg : messages) {
					sb.append("<|im_start|>").append(msg.role()).append("\n");
					if (msg.isAssistant())
						sb.append(THINK_OFF);
					sb.append(msg.content()).append(IM_END).append("\n");
				}
				sb.append("<|im_start|>assistant\n").append(THINK_OFF);
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "qwen3";
			}
		};
	}

	/**
	 * ChatML template — used by Qwen2, OpenHermes, and as default fallback.
	 * <|im_start|>role\n{content}<|im_end|>\n
	 */
	static ChatTemplate chatml() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				for (ChatMessage msg : messages) {
					sb.append("<|im_start|>").append(msg.role()).append("\n").append(msg.content())
							.append("<|im_end|>\n");
				}
				sb.append("<|im_start|>assistant\n");
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "chatml";
			}
		};
	}

	/**
	 * Phi-3 chat template. {@code <|user|>\n{user}<|end|>\n<|assistant|>\n}
	 *
	 * Phi-3 and Phi-3.5 Mini Instruct are fine-tuned with this exact format. System
	 * messages are prepended to the first user turn separated by a newline.
	 */
	static ChatTemplate phi3() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				String pendingSystem = null;
				for (ChatMessage msg : messages) {
					switch (msg.role()) {
					case "system" -> pendingSystem = msg.content();
					case "user" -> {
						sb.append("<|user|>\n");
						if (pendingSystem != null) {
							sb.append(pendingSystem).append("\n");
							pendingSystem = null;
						}
						sb.append(msg.content()).append("<|end|>\n");
					}
					case "assistant" -> sb.append("<|assistant|>\n").append(msg.content()).append("<|end|>\n");
					}
				}
				sb.append("<|assistant|>\n");
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "phi3";
			}
		};
	}

	// ── Registry ─────────────────────────────────────────────────────────────

	/**
	 * moondream2 / phi-2 completion template.
	 *
	 * <p>moondream2 was fine-tuned on a raw Q&A format with no chat role markers:
	 * <pre>
	 *   Question: {user}
	 *
	 *   Answer: {assistant}
	 * </pre>
	 *
	 * <p>The {@link cab.ml.juno.player.VisionChatHandler} pre-formats vision requests
	 * as {@code [image_tokens]\n\nQuestion: {text}\n\nAnswer:} and sets the content of
	 * the user message to this complete string.  This template detects that pattern
	 * (content ending with {@code "\n\nAnswer:"}) and emits it unchanged; otherwise
	 * it wraps plain text in the Q&A format itself.
	 */
	static ChatTemplate moondream() {
		return new ChatTemplate() {
			@Override
			public String format(List<ChatMessage> messages) {
				StringBuilder sb = new StringBuilder();
				String pendingSystem = null;
				for (ChatMessage msg : messages) {
					String content = msg.content() != null ? msg.content() : "";
					switch (msg.role()) {
					case "system" -> pendingSystem = content;
					case "user" -> {
						if (pendingSystem != null) {
							sb.append(pendingSystem).append("\n\n");
							pendingSystem = null;
						}
						if (content.endsWith("\n\nAnswer:")) {
							// VisionChatHandler already embedded the full format — emit as-is.
							sb.append(content);
						} else {
							sb.append("Question: ").append(content).append("\n\nAnswer:");
						}
					}
					case "assistant" -> sb.append(" ").append(content).append("<|endoftext|>\n\n");
					default -> {}
					}
				}
				return sb.toString();
			}

			@Override
			public String modelType() {
				return "moondream";
			}
		};
	}

	// ── Registry ─────────────────────────────────────────────────────────────

	/** All built-in templates keyed by modelType. */
	Map<String, ChatTemplate> BUILT_IN = Map.ofEntries(
			Map.entry("llama3", llama3()),
			Map.entry("mistral", mistral()),
			Map.entry("gemma", gemma()),
			Map.entry("chatml", chatml()),
			Map.entry("tinyllama", tinyllama()),
			Map.entry("zephyr", tinyllama()),
			Map.entry("phi3", phi3()),
			Map.entry("phi-3", phi3()),
			Map.entry("qwen", chatml()),
			Map.entry("qwen2", chatml()),
			Map.entry("qwen2.5", chatml()),
			Map.entry("qwen3", qwen3()),
			Map.entry("deepseek-r1", new DeepSeekR1ChatTemplate(true)),
			Map.entry("moondream", moondream()),
			Map.entry("phi2", moondream()));

	/**
	 * Resolve a template by model type string. Falls back to ChatML for unknown
	 * model types.
	 *
	 * <p>
	 * Resolution order:
	 * <ol>
	 * <li><b>Exact match</b> — {@code "phi3"} → phi3, {@code "tinyllama"} →
	 * tinyllama, etc.
	 * <li><b>Substring match</b> — {@code "llama3-8b"} contains {@code "llama3"} →
	 * llama3. Keys are checked longest-first to avoid shorter keys shadowing longer
	 * ones (e.g. "tinyllama" must win over "llama" for a "tinyllama-1b" input).
	 * <li><b>Default</b> — ChatML for anything unrecognised.
	 * </ol>
	 */
	static ChatTemplate forModelType(String modelType) {
		if (modelType == null)
			return chatml();
		String key = modelType.toLowerCase().strip();

		// 1. Exact match
		ChatTemplate exact = BUILT_IN.get(key);
		if (exact != null)
			return exact;

		// 2. Substring match — longest key first to avoid "llama" shadowing "tinyllama"
		return BUILT_IN.entrySet().stream().filter(e -> key.contains(e.getKey()))
				.max(java.util.Comparator.comparingInt(e -> e.getKey().length())).map(java.util.Map.Entry::getValue)
				.orElse(chatml());
	}
}