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
package cab.ml.juno.master;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.EnumSet;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.master.ModelLiveChecks.LiveCheck;
import cab.ml.juno.master.ModelLiveChecks.Suite;

/** The {@code ./juno test} entry point's argument handling and exit codes; no model file needed. */
class ModelLiveRunnerTest {

	@TempDir
	Path tmp;

	private final ByteArrayOutputStream buf = new ByteArrayOutputStream();
	private final PrintStream out = new PrintStream(buf, true, StandardCharsets.UTF_8);

	@Test
	void ptype_all_runs_every_suite() {
		assertThat(ModelLiveRunner.suitesFor("all")).isEqualTo(EnumSet.allOf(Suite.class));
		assertThat(ModelLiveRunner.suitesFor(null)).isEqualTo(EnumSet.allOf(Suite.class));
		assertThat(ModelLiveRunner.suitesFor(" ALL ")).isEqualTo(EnumSet.allOf(Suite.class));
	}

	@Test
	void ptype_filters_the_cluster_suite_and_keeps_the_in_process_prefill() {
		assertThat(ModelLiveRunner.suitesFor("pipeline")).containsExactlyInAnyOrder(Suite.PIPELINE, Suite.PREFILL,
				Suite.CONTEXT_SHIFT, Suite.SHARED_PREFIX);
		assertThat(ModelLiveRunner.suitesFor("tensor")).containsExactlyInAnyOrder(Suite.TENSOR, Suite.PREFILL,
				Suite.CONTEXT_SHIFT, Suite.SHARED_PREFIX);
	}

	@Test
	void unknown_ptype_is_rejected_with_its_value() {
		assertThatThrownBy(() -> ModelLiveRunner.suitesFor("ring")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("ring");
	}

	@Test
	void exit_code_is_zero_only_when_every_check_passed() {
		LiveCheck ok = new LiveCheck(1, "a", true, "");
		LiveCheck bad = new LiveCheck(2, "b", false, "why");
		assertThat(ModelLiveRunner.exitCode(List.of(ok, ok))).isZero();
		assertThat(ModelLiveRunner.exitCode(List.of(ok, bad))).isEqualTo(1);
		assertThat(ModelLiveRunner.exitCode(List.of())).as("no check run is not a pass").isEqualTo(1);
	}

	@Test
	void missing_model_argument_prints_usage_and_exits_two() {
		assertThat(ModelLiveRunner.run(new String[0], "all", out)).isEqualTo(2);
		assertThat(printed()).contains("Usage");
	}

	@Test
	void multi_turn_bar_defaults_to_more_than_twenty_prompt_tokens() {
		assertThat(ModelLiveChecks.multiTurnMinPromptTokens(null)).isEqualTo(21);
		assertThat(ModelLiveChecks.multiTurnMinPromptTokens(" ")).isEqualTo(21);
		assertThat(ModelLiveChecks.multiTurnMinPromptTokens(" 20 ")).isEqualTo(20);
	}

	@Test
	void multi_turn_bar_must_be_a_positive_whole_number() {
		for (String bad : new String[] { "0", "-3", "twenty", "2.5" })
			assertThatThrownBy(() -> ModelLiveChecks.multiTurnMinPromptTokens(bad))
					.isInstanceOf(IllegalArgumentException.class).hasMessageContaining(bad)
					.hasMessageContaining("--multi-turn-min-prompt-tokens");
	}

	@Test
	void multi_turn_check_holds_the_prompt_to_the_configured_bar() {
		// the DeepSeek-R1 format renders the check's conversation in exactly 20 tokens
		assertThatThrownBy(() -> ModelLiveChecks.requireMultiTurnPromptTokens(20, 21))
				.hasMessageContaining("prompt tokens (20)").hasMessageContaining("at least 21")
				.hasMessageContaining("--multi-turn-min-prompt-tokens");
		ModelLiveChecks.requireMultiTurnPromptTokens(20, 20);
		ModelLiveChecks.requireMultiTurnPromptTokens(30, 21);
	}

	@Test
	void a_reply_that_is_all_reasoning_still_counts_as_a_response() {
		var onlyReasoning = new cab.ml.juno.coordinator.GenerationResult("r", "", List.of(1, 2), 5, 2,
				cab.ml.juno.coordinator.GenerationResult.StopReason.MAX_TOKENS, java.time.Instant.now(),
				java.time.Duration.ZERO, "Let me think");
		assertThat(ModelLiveChecks.reply(onlyReasoning)).isEqualTo("Let me think");
		var plain = new cab.ml.juno.coordinator.GenerationResult("r", "Hi", List.of(1), 5, 1,
				cab.ml.juno.coordinator.GenerationResult.StopReason.EOS_TOKEN, java.time.Instant.now(),
				java.time.Duration.ZERO);
		assertThat(ModelLiveChecks.reply(plain)).isEqualTo("Hi");
	}

	@Test
	void bad_multi_turn_bar_exits_two_before_any_model_is_read() throws IOException {
		Path model = Files.createFile(tmp.resolve("m.gguf"));
		assertThat(ModelLiveRunner.run(new String[] { model.toString() }, "all", "0", out)).isEqualTo(2);
		assertThat(printed()).contains("--multi-turn-min-prompt-tokens").contains("0");
	}

	@Test
	void bad_ptype_exits_two() throws IOException {
		Path model = Files.createFile(tmp.resolve("m.gguf"));
		assertThat(ModelLiveRunner.run(new String[] { model.toString() }, "ring", out)).isEqualTo(2);
		assertThat(printed()).contains("ring");
	}

	@Test
	void missing_model_file_exits_one_naming_it() {
		String path = tmp.resolve("absent.gguf").toString();
		assertThat(ModelLiveRunner.run(new String[] { path }, "all", out)).isEqualTo(1);
		assertThat(printed()).contains("absent.gguf");
	}

	@Test
	void unreadable_model_file_exits_one_instead_of_throwing() throws IOException {
		Path junk = Files.writeString(tmp.resolve("junk.gguf"), "not a gguf file");
		assertThat(ModelLiveRunner.run(new String[] { junk.toString() }, "all", out)).isEqualTo(1);
		assertThat(printed()).contains("junk.gguf");
	}

	private String printed() {
		return buf.toString(StandardCharsets.UTF_8);
	}
}
