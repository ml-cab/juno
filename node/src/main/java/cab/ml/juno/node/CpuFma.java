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

import java.lang.management.ManagementFactory;
import java.util.logging.Logger;

import com.sun.management.HotSpotDiagnosticMXBean;

/**
 * Multiply-add for the encoder kernels: fused where the CPU has an FMA instruction, multiply then add where it does
 * not.
 *
 * <p>{@code Math.fma} and {@code FloatVector.fma} return the exactly rounded fused result on every CPU. With an FMA
 * instruction that is one instruction per lane; without one the JDK computes it through {@code BigDecimal}, about a
 * thousand times slower, so an encoder that answers in milliseconds takes minutes. On such a CPU these methods round
 * twice instead (the product, then the sum), at vector speed. The choice is made once per JVM from HotSpot's
 * {@code UseFMA} flag, which the JVM sets from the CPU's features; a JVM that does not expose the flag is taken to have
 * FMA.
 *
 * <p>Vector code tests the flag where it multiplies, {@code CpuFma.HARDWARE ? a.fma(b, c) : a.mul(b).add(c)}, and
 * does not call a helper: no kernel method takes or returns a Vector API type (area kernels). The flag is a constant,
 * so the compiled kernels on an FMA CPU are the fused code alone. Vector and scalar forms make the same choice, so a
 * lane computes the bits of its scalar form on either kind of CPU; results differ between the two kinds of CPU in the
 * last bits only.
 */
final class CpuFma {

	private static final Logger log = Logger.getLogger(CpuFma.class.getName());

	/** Whether this JVM runs fused multiply-add as one instruction. */
	static final boolean HARDWARE = detect();

	private CpuFma() {
	}

	private static boolean detect() {
		boolean hardware;
		try {
			HotSpotDiagnosticMXBean bean = ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean.class);
			hardware = bean == null || !"false".equals(bean.getVMOption("UseFMA").getValue());
		} catch (RuntimeException | LinkageError e) {
			hardware = true;
		}
		if (!hardware)
			log.info("This CPU has no fused multiply-add instruction: the encoders multiply, then add (results differ "
					+ "from an FMA CPU in the last bits only)");
		return hardware;
	}

	/** {@code a * b + c}. */
	static float fma(float a, float b, float c) {
		return HARDWARE ? Math.fma(a, b, c) : a * b + c;
	}
}
