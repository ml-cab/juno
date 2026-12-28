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
package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.node.MmqOptions;

/**
 * {@code --mmq} is described in the console's help and in both launchers' {@code cluster} and {@code local} help, five
 * texts written by hand. They must say the same: the formats that stay packed, the default, and what {@code off} is.
 */
@DisplayName("--mmq: one description in every help text")
class PackedWeightsHelpTest {

	private static final Pattern OPTION = Pattern.compile("^\\s*--[a-z]");

	@Test
	void the_console_names_the_packed_formats_the_default_and_the_baseline() throws Exception {
		List<String> texts = descriptions(console());
		assertThat(texts).as("--mmq in the console help").hasSize(1);
		assertThat(texts.get(0)).contains(MmqOptions.PACKED_FORMATS, "default: auto", "debugging baseline",
				MmqOptions.ENV_PROPERTY);
	}

	@Test
	void both_launchers_repeat_the_console_for_cluster_and_local() throws Exception {
		String console = descriptions(console()).get(0);
		assertThat(descriptions(echoed("scripts/run.sh"))).as("run.sh: cluster, local").containsExactly(console, console);
		assertThat(descriptions(echoed("scripts/run.bat"))).as("run.bat: cluster, local").containsExactly(console, console);
	}

	/** Each {@code --mmq} entry: its line and the continuation lines below it, on one line with single spaces. */
	private static List<String> descriptions(List<String> help) {
		List<String> out = new ArrayList<>();
		for (int i = 0; i < help.size(); i++) {
			if (!help.get(i).strip().startsWith("--mmq "))
				continue;
			StringBuilder text = new StringBuilder(help.get(i));
			while (i + 1 < help.size() && !help.get(i + 1).isBlank() && !OPTION.matcher(help.get(i + 1)).find())
				text.append(' ').append(help.get(++i));
			out.add(text.toString().strip().replaceAll("\\s+", " "));
		}
		return out;
	}

	private static List<String> console() throws Exception {
		PrintStream out = System.out;
		ByteArrayOutputStream bytes = new ByteArrayOutputStream();
		System.setOut(new PrintStream(bytes, true, StandardCharsets.UTF_8));
		try {
			Method help = ConsoleMain.class.getDeclaredMethod("printHelp");
			help.setAccessible(true);
			help.invoke(null);
		} finally {
			System.setOut(out);
		}
		return bytes.toString(StandardCharsets.UTF_8).lines().toList();
	}

	/** The lines a launcher echoes, without the quotes of {@code run.sh} and the carets of {@code run.bat}. */
	private static List<String> echoed(String script) throws Exception {
		return LauncherParityTest.read(script).stream().map(String::strip).filter(l -> l.startsWith("echo"))
				.map(l -> l.replaceFirst("^echo[. ]?", "").replaceAll("^\"|\"$", "").replace("^", "")).toList();
	}
}
