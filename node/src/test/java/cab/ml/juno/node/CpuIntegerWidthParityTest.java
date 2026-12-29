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
 * Parity of the 256-bit CPU integer kernels with the 128-bit kernels ({@link CpuIntegerWidthParityChecks}), run in a
 * child JVM.
 *
 * <p>Run in the test JVM, the 256-bit calls left 256-bit shapes in the type profiles and trap counts of the JDK's
 * shared Vector API methods. Once those counts reach HotSpot's trap limits, C2 stops speculating the exact vector class
 * there for every caller, and the 128-bit prefill matmul of later tests boxed its vectors
 * ({@link CpuKernelVectorEscapeTest} read 0.4 to 3 MB per call). A server runs one integer lane width for its whole
 * life.
 */
class CpuIntegerWidthParityTest {

	@Test
	void widthParityChecksPassInAChildJvm() throws IOException, InterruptedException {
		List<String> cmd = List.of(ProcessHandle.current().info().command().orElse("java"), "--add-modules",
				"jdk.incubator.vector", "-Djuno.cpu.nativeKernels=off",
				"-cp", System.getProperty("java.class.path"), ChildJvmChecks.class.getName(),
				CpuIntegerWidthParityChecks.class.getName());
		Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
		p.getOutputStream().close();
		String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
		assertThat(p.waitFor(600, TimeUnit.SECONDS)).as("child JVM finished").isTrue();
		assertThat(p.exitValue()).as("child JVM exit code; output:%n%s", out).isZero();
		assertThat(out).as("the child's reading").contains("checks passed: 25");
	}
}
