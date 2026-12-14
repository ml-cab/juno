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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;

/**
 * Weights in native memory (as a mapped model file is) give every CPU kernel the same bits as the same bytes in a heap
 * array ({@link MappedWeightKernelParityChecks}), run in a child JVM so that the heap segments and the
 * weight-stationary kernels' lane widths stay out of the test JVM's profiles (see the checks class).
 */
class MappedWeightKernelParityTest {

	@Test
	void parityChecksPassInAChildJvm() throws IOException, InterruptedException {
		List<String> cmd = List.of(ProcessHandle.current().info().command().orElse("java"), "--add-modules",
				"jdk.incubator.vector", "-cp", System.getProperty("java.class.path"), ChildJvmChecks.class.getName(),
				MappedWeightKernelParityChecks.class.getName());
		Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
		p.getOutputStream().close();
		String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
		assertThat(p.waitFor(600, TimeUnit.SECONDS)).as("child JVM finished").isTrue();
		assertThat(p.exitValue()).as("child JVM exit code; output:%n%s", out).isZero();
		assertThat(out).as("the child's reading").contains("checks passed: 28");
	}
}
