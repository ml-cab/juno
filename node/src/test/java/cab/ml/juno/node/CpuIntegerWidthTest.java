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

import org.junit.jupiter.api.Test;

/**
 * Selection of the CPU integer kernels' lane width ({@link CpuIntegerWidth}):
 * the widest the host supports by default, 128 bits where it has no 256-bit
 * integer instructions, and a forced width through {@code -Djuno.cpu.integerWidth}.
 */
class CpuIntegerWidthTest {

	@Test
	void autoTakesTheWidestTheHostSupportsAndFallsBackTo128() {
		for (int preferred : new int[] { 64, 128, 256, 512 }) {
			int expected = preferred >= 256 ? 256 : 128;
			for (String setting : new String[] { null, "auto", " AUTO ", "" })
				assertThat(CpuIntegerWidth.select(setting, preferred)).as("setting '%s', preferred %d", setting, preferred)
						.isEqualTo(expected);
		}
	}

	@Test
	void aForcedWidthOverridesTheHost() {
		assertThat(CpuIntegerWidth.select("128", 256)).isEqualTo(128);
		assertThat(CpuIntegerWidth.select("128", 512)).isEqualTo(128);
		assertThat(CpuIntegerWidth.select("256", 128)).isEqualTo(256);
		assertThat(CpuIntegerWidth.select(" 256 ", 256)).isEqualTo(256);
	}

	@Test
	void anUnsupportedWidthFailsClosed() {
		for (String bad : new String[] { "512", "64", "wide", "128bit" })
			assertThatThrownBy(() -> CpuIntegerWidth.select(bad, 256)).as(bad)
					.isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining(CpuIntegerWidth.PROPERTY)
					.hasMessageContaining(bad);
	}

	@Test
	void theSelectedWidthIsTheSelectionForThisHost() {
		assertThat(CpuIntegerWidth.BITS)
				.isEqualTo(CpuIntegerWidth.select(System.getProperty(CpuIntegerWidth.PROPERTY), CpuIntegerWidth.preferredBits()));
		assertThat(CpuIntegerWidth.WIDE).isEqualTo(CpuIntegerWidth.BITS == 256);
		if (System.getProperty(CpuIntegerWidth.PROPERTY) == null)
			assertThat(CpuIntegerWidth.BITS).as("the default follows the host")
					.isEqualTo(CpuIntegerWidth.preferredBits() >= 256 ? 256 : 128);
	}

	@Test
	void summaryNamesTheWidthAndTheHostsPreference() {
		String s = CpuIntegerWidth.summary();
		assertThat(s).contains(CpuIntegerWidth.BITS + "-bit").contains("preferred " + CpuIntegerWidth.preferredBits() + "-bit");
		assertThat(VectorQuantKernels.diagnosticSummary()).contains(s);
	}
}
