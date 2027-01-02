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

/**
 * The DeepSeek-R1 chat format, as the embedded template of the DeepSeek-R1-Distill files defines it:
 * {@code <｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜>{reply}<｜end▁of▁sentence｜>...<｜Assistant｜>}.
 *
 * <p>
 * The system prompt goes first, right after the BOS piece, wherever it stands in the conversation; when there are
 * several, the last one is used. An earlier reply keeps only what follows its last {@code </think>}, so reasoning is
 * never fed back.
 *
 * <p>
 * Two revisions of the template are published and both are in GGUF files: the current one ends the prompt inside an
 * open {@code <think>\n} (the reply starts with reasoning and carries no opening tag), the earlier one ends it at
 * {@code <｜Assistant｜>} (the model writes the tag itself). {@link #opensReasoning()} says which this instance renders;
 * the named template is the current revision, and {@link GgufChatTemplateResolver} picks the one a file's own template
 * uses.
 *
 * <p>
 * The embedded template uses {@code set} and {@code namespace}, which {@link MiniJinjaTemplate} refuses, so this is the
 * template those files render with. Tool turns are not rendered: the distills' vocabulary has no tool-call pieces.
 */
final class DeepSeekR1ChatTemplate implements ChatTemplate {

	static final String BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>";
	static final String EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>";
	static final String USER = "<\uff5cUser\uff5c>";
	static final String ASSISTANT = "<\uff5cAssistant\uff5c>";
	private static final String THINK_OPEN = "<think>\n";
	private static final String THINK_CLOSE = "</think>";

	private final boolean opensReasoning;

	/** @param opensReasoning whether the prompt ends inside an open {@code <think>} (the current revision) */
	DeepSeekR1ChatTemplate(boolean opensReasoning) {
		this.opensReasoning = opensReasoning;
	}

	/**
	 * The revision an embedded template source is: the current one names {@code <think>} right after the assistant
	 * piece of its generation prompt.
	 */
	static DeepSeekR1ChatTemplate forSource(String embeddedSource) {
		return new DeepSeekR1ChatTemplate(embeddedSource == null || embeddedSource.contains(ASSISTANT + "<think>"));
	}

	/** Whether a reply to this template's prompt starts inside reasoning, with no opening tag. */
	boolean opensReasoning() {
		return opensReasoning;
	}

	@Override
	public String format(List<ChatMessage> messages) {
		String system = "";
		for (ChatMessage m : messages)
			if (m.isSystem())
				system = m.content();
		StringBuilder sb = new StringBuilder(BOS).append(system);
		for (ChatMessage m : messages) {
			if (m.isUser())
				sb.append(USER).append(m.content());
			else if (m.isAssistant())
				sb.append(ASSISTANT).append(afterReasoning(m.content())).append(EOS);
		}
		sb.append(ASSISTANT);
		return opensReasoning ? sb.append(THINK_OPEN).toString() : sb.toString();
	}

	private static String afterReasoning(String content) {
		int close = content.lastIndexOf(THINK_CLOSE);
		return close < 0 ? content : content.substring(close + THINK_CLOSE.length());
	}

	@Override
	public String modelType() {
		return "deepseek-r1";
	}
}
