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

import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** {@link EncoderGelu}: the flag, the exact form's accuracy, and vector lanes equal to the scalar form. */
@DisplayName("EncoderGelu")
class EncoderGeluTest {

	/** GELU from erf by its all-positive series, about 1e-16 relative. */
	private static double reference(double z) {
		double a = Math.abs(z / Math.sqrt(2));
		if (a >= 6)
			return z > 0 ? z : 0;
		double t = 2 * a * a, term = 1, sum = 1;
		for (int n = 1; term > 1e-17 * sum; n++) {
			term *= t / (2 * n + 1);
			sum += term;
		}
		return 0.5 * z * (1 + Math.signum(z) * 2 * a / Math.sqrt(Math.PI) * Math.exp(-a * a) * sum);
	}

	@Test
	@DisplayName("--encoderGelu accepts tanh and exact (blank is tanh) and refuses anything else, naming the flag")
	void parsesFlag() {
		assertThat(EncoderGelu.parse(null)).isEqualTo(EncoderGelu.Mode.TANH);
		assertThat(EncoderGelu.parse(" EXACT ")).isEqualTo(EncoderGelu.Mode.EXACT);
		assertThat(EncoderGelu.parse("tanh")).isEqualTo(EncoderGelu.Mode.TANH);
		assertThatThrownBy(() -> EncoderGelu.parse("erf")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("--encoderGelu");
	}

	@Test
	@DisplayName("exact is within 5e-7 of the true GELU on [-10, 10]; tanh is off by up to 4.7e-4")
	void exactIsExact() {
		double worstExact = 0, worstTanh = 0;
		for (double x = -10; x <= 10; x += 1e-3) {
			double want = reference((float) x);
			worstExact = Math.max(worstExact, Math.abs(EncoderGelu.exact((float) x) - want));
			worstTanh = Math.max(worstTanh, Math.abs(Phi2TransformerHandler.gelu((float) x) - want));
		}
		assertThat(worstExact).isLessThan(5e-7);
		assertThat(worstTanh).isGreaterThan(4e-4);
	}

	@Test
	@DisplayName("the vector path gives the scalar form's bits for every value, tails included")
	void vectorEqualsScalar() {
		Random r = new Random(3);
		float[][] u = new float[7][1031];
		float[][] want = new float[7][1031];
		for (int i = 0; i < u.length; i++)
			for (int c = 0; c < u[i].length; c++) {
				u[i][c] = (float) (r.nextGaussian() * 3);
				want[i][c] = EncoderGelu.exact(u[i][c]);
			}
		EncoderGelu.exactInPlace(u);
		for (int i = 0; i < u.length; i++)
			assertThat(u[i]).containsExactly(want[i]);
	}
}
