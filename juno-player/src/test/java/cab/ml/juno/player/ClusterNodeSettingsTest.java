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

import java.util.HashMap;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * A forked node is a JVM of its own: a flag the console stored as a system property reaches it only when the harness
 * passes it on. One that is not passed on is accepted and does nothing.
 */
@DisplayName("ClusterHarness: the settings a forked node receives")
class ClusterNodeSettingsTest {

	private final Map<String, String> before = new HashMap<>();

	@AfterEach
	void restore() {
		before.forEach((key, value) -> {
			if (value == null)
				System.clearProperty(key);
			else
				System.setProperty(key, value);
		});
	}

	private void set(String key, String value) {
		before.putIfAbsent(key, System.getProperty(key));
		if (value == null)
			System.clearProperty(key);
		else
			System.setProperty(key, value);
	}

	@ParameterizedTest(name = "{0}={1}")
	@CsvSource({ "JUNO_GPU_LAYERS, 4", "JUNO_MMQ, off", "JUNO_GPU_ATTENTION, off", "JUNO_GPU_RESIDENCY, off",
			"JUNO_CACHE_TYPE_K, q8_0", "JUNO_USE_GPU, false" })
	void a_gpu_setting_of_the_launch_reaches_every_node(String key, String value) {
		set(key, value);
		assertThat(ClusterHarness.nodeSettings()).containsOnlyOnce("-D" + key + "=" + value);
	}

	@Test
	void a_setting_the_launch_does_not_give_is_left_to_the_nodes_default() {
		set("JUNO_MMQ", null);
		set("JUNO_GPU_LAYERS", " ");
		assertThat(ClusterHarness.nodeSettings()).noneMatch(s -> s.startsWith("-DJUNO_MMQ="))
				.noneMatch(s -> s.startsWith("-DJUNO_GPU_LAYERS="));
	}
}
