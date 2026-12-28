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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@DisplayName("MmqOptions — parse and prefer")
class MmqOptionsTest {

	private String original;

	@AfterEach
	void restore() {
		if (original == null)
			System.clearProperty(MmqOptions.ENV_PROPERTY);
		else
			System.setProperty(MmqOptions.ENV_PROPERTY, original);
	}

	@Test
	@DisplayName("parse on|off|auto and aliases")
	void parse_values() {
		assertThat(MmqOptions.parse("off").mode()).isEqualTo(MmqOptions.Mode.OFF);
		assertThat(MmqOptions.parse("ON").mode()).isEqualTo(MmqOptions.Mode.ON);
		assertThat(MmqOptions.parse("auto").mode()).isEqualTo(MmqOptions.Mode.AUTO);
		assertThat(MmqOptions.parse("1").mode()).isEqualTo(MmqOptions.Mode.ON);
		assertThat(MmqOptions.parse("0").mode()).isEqualTo(MmqOptions.Mode.OFF);
	}

	@Test
	@DisplayName("nothing given is auto, the one default, however the setting arrives")
	void blank_is_the_default() {
		assertThat(MmqOptions.parse(null).mode()).isEqualTo(MmqOptions.Mode.AUTO);
		assertThat(MmqOptions.parse(" ").mode()).isEqualTo(MmqOptions.Mode.AUTO);
		original = System.getProperty(MmqOptions.ENV_PROPERTY);
		System.setProperty(MmqOptions.ENV_PROPERTY, "");
		assertThat(MmqOptions.fromEnv().mode()).isEqualTo(
				MmqOptions.parse(System.getenv(MmqOptions.ENV_PROPERTY)).mode());
	}

	@Test
	@DisplayName("the formats the help texts name are the ones with a packed kernel")
	void packed_formats() {
		List<String> names = Arrays.stream(MmqLayout.values()).map(Enum::name).toList();
		List<String> k = names.stream().filter(n -> n.endsWith("_K")).sorted().toList();
		List<String> other = names.stream().filter(n -> !n.endsWith("_K")).toList();
		assertThat(k).as("no gap in the range").hasSize(k.getLast().charAt(1) - k.getFirst().charAt(1) + 1);
		assertThat(MmqOptions.PACKED_FORMATS).isEqualTo(k.getFirst() + " to " + k.getLast() + ", "
				+ String.join(", ", other.subList(0, other.size() - 1)) + " and " + other.getLast());
	}

	@Test
	@DisplayName("the effective mode says what off, or a machine without CUDA, comes to")
	void effective() {
		original = System.getProperty(MmqOptions.ENV_PROPERTY);
		System.setProperty(MmqOptions.ENV_PROPERTY, "off");
		assertThat(MmqOptions.effective())
				.isEqualTo(CudaAvailability.isAvailable() ? "FP16: --mmq off" : "none: no CUDA device");
	}

	@Test
	@Tag("gpu")
	@DisplayName("auto on a CUDA device whose kernels load is packed")
	void effective_packed() {
		assumeTrue(CudaAvailability.isAvailable(), "no CUDA device");
		original = System.getProperty(MmqOptions.ENV_PROPERTY);
		System.setProperty(MmqOptions.ENV_PROPERTY, "auto");
		assertThat(MmqOptions.effective()).isEqualTo("packed");
	}

	@Test
	@DisplayName("invalid spec fails closed")
	void parse_invalid() {
		assertThatThrownBy(() -> MmqOptions.parse("maybe"))
				.isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("on|off|auto");
	}

	@Test
	@DisplayName("preferMmq respects mode")
	void prefer_mmq() {
		assertThat(MmqOptions.off().preferMmq()).isFalse();
		assertThat(MmqOptions.on().preferMmq()).isTrue();
		assertThat(MmqOptions.auto().preferMmq()).isEqualTo(CudaAvailability.isAvailable());
	}

	@Test
	@DisplayName("fromEnv reads JUNO_MMQ")
	void from_env() {
		original = System.getProperty(MmqOptions.ENV_PROPERTY);
		System.setProperty(MmqOptions.ENV_PROPERTY, "on");
		assertThat(MmqOptions.fromEnv().mode()).isEqualTo(MmqOptions.Mode.ON);
	}
}
