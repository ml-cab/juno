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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** {@link PackedMmqMicrobench} on a small shape: one line per mode and type, every round read, in the kit's format. */
@Tag("gpu")
@DisplayName("Packed-weight MMQ microbench")
class PackedMmqMicrobenchTest {

	private static final Pattern LINE = Pattern.compile("\\{\"shape\":\"256x512\",\"mode\":\"(\\w+)\",\"type\":\"(\\w+)\","
			+ "\"rotation\":3,\"ms\":([0-9.]+),\"rounds_ms\":\\[([0-9.]+),([0-9.]+)\\],\"device_bytes\":(\\d+)\\}");

	@Test
	@DisplayName("times every type in every mode and prints one JSON line each")
	void timesEveryTypeInEveryMode() {
		assumeTrue(CudaAvailability.isAvailable() && CudaDriverBindings.isAvailable(), "No CUDA - skipping");
		List<MmqLayout> types = List.of(MmqLayout.Q4_K, MmqLayout.Q2_K, MmqLayout.Q3_K, MmqLayout.Q8_0, MmqLayout.Q4_0,
				MmqLayout.IQ4_NL);
		List<String> lines = PackedMmqMicrobench.run(List.of(new int[] { 256, 512 }), types, 3, 2, 0.5, 10);
		String[] modes = PackedMmqMicrobench.MODES.split(",");
		assertThat(lines).hasSize(modes.length * types.size());
		for (int i = 0; i < lines.size(); i++) {
			Matcher m = LINE.matcher(lines.get(i));
			assertThat(m.matches()).as(lines.get(i)).isTrue();
			MmqLayout type = types.get(i % types.size());
			assertThat(m.group(1)).isEqualTo(modes[i / types.size()]);
			assertThat(m.group(2)).isEqualTo(type.name());
			double a = Double.parseDouble(m.group(4)), b = Double.parseDouble(m.group(5));
			assertThat(Double.parseDouble(m.group(3))).as("median of two rounds is the larger").isEqualTo(Math.max(a, b));
			assertThat(Math.min(a, b)).isPositive();
			assertThat(Long.parseLong(m.group(6))).isEqualTo(type.deviceBytes(256, 512));
		}
	}

	@Test
	@DisplayName("with route widths, times the tiled and the dequantize route at each width")
	void timesBothRoutesAtEachWidth() {
		assumeTrue(CudaAvailability.isAvailable() && CudaDriverBindings.isAvailable(), "No CUDA - skipping");
		List<String> lines = PackedMmqMicrobench.runRoutes(List.of(new int[] { 256, 512 }), List.of(MmqLayout.Q2_K),
				new int[] { 16, 48 }, 0, 2, 0.5, 10);
		assertThat(lines).hasSize(4);
		String[] expected = { "\"width\":16,\"route\":\"tiled\"", "\"width\":16,\"route\":\"dequant\"",
				"\"width\":48,\"route\":\"tiled\"", "\"width\":48,\"route\":\"dequant\"" };
		for (int i = 0; i < 4; i++)
			assertThat(lines.get(i)).startsWith("{\"shape\":\"256x512\",\"mode\":\"route\",\"type\":\"Q2_K\"," + expected[i]
					+ ",\"rotation\":0,\"ms\":");
	}
}
