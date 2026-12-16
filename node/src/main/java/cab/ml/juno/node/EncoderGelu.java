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

import java.util.Locale;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * {@code --encoderGelu tanh|exact} (default {@code tanh}): the GELU of the {@code bert} encoders
 * ({@link BertEncoderHandler}: the BERT and XLM-RoBERTa embedding models and rerankers). {@code tanh} is the
 * approximation {@code x/2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))}, within 4.7e-4 of the exact function;
 * {@code exact} is {@code x/2 (1 + erf(x / sqrt 2))}, the activation those models were trained with, within 5e-7. Other
 * encoders and every decoder keep their own activation.
 *
 * <p>
 * The exact form runs on the Vector API: erf from the Abramowitz-Stegun rational form (7.1.26), its exponential from
 * {@link EncoderMath#expLanes} (exactly specified lane operations, so the result does not depend on JIT state or
 * thread count).
 *
 * <p>
 * {@code ConsoleMain} sets the system property {@value #PROPERTY}; the launchers export {@value #ENV}.
 */
public final class EncoderGelu {

	/** The system property carrying {@code --encoderGelu}. */
	public static final String PROPERTY = "juno.encoderGelu";

	/** The environment variable the launchers export for {@code --encoderGelu}. */
	public static final String ENV = "JUNO_ENCODER_GELU";

	/** The two GELU forms. */
	public enum Mode {
		TANH, EXACT;

		/** The flag spelling. */
		public String flagValue() {
			return name().toLowerCase(Locale.ROOT);
		}
	}

	private static final VectorSpecies<Float> F = FloatVector.SPECIES_PREFERRED;
	private static final float INV_SQRT2 = (float) (1 / Math.sqrt(2));
	/** Abramowitz-Stegun 7.1.26: erf(a) = 1 - t (A1 + t (A2 + t (A3 + t (A4 + t A5)))) e^(-a^2), t = 1 / (1 + P a). */
	private static final float P = 0.3275911f, A1 = 0.254829592f, A2 = -0.284496736f, A3 = 1.421413741f,
			A4 = -1.453152027f, A5 = 1.061405429f;

	private EncoderGelu() {
	}

	/**
	 * Parses a {@code --encoderGelu} value; {@code null} or blank is {@code tanh}.
	 *
	 * @throws IllegalArgumentException naming the flag and the accepted values
	 */
	public static Mode parse(String value) {
		if (value == null || value.isBlank())
			return Mode.TANH;
		return switch (value.trim().toLowerCase(Locale.ROOT)) {
		case "tanh" -> Mode.TANH;
		case "exact" -> Mode.EXACT;
		default -> throw new IllegalArgumentException(
				"--encoderGelu " + value + ": expected tanh or exact (system property " + PROPERTY + ")");
		};
	}

	/** The mode of this process: {@value #PROPERTY}, else {@value #ENV}, else {@code tanh}. */
	public static Mode configured() {
		String value = System.getProperty(PROPERTY);
		return parse(value != null ? value : System.getenv(ENV));
	}

	/** The exact GELU in place on every value, rows spread over the CPU pool. */
	static void exactInPlace(float[][] u) {
		CpuThreads.forEach(u.length, i -> exactInPlace(u[i]));
	}

	static void exactInPlace(float[] row) {
		int lanes = F.length(), bound = F.loopBound(row.length), j = 0;
		for (; j < bound; j += lanes) {
			FloatVector x = FloatVector.fromArray(F, row, j);
			FloatVector a = x.mul(INV_SQRT2).abs();
			FloatVector t = FloatVector.broadcast(F, 1f).div(CpuFma.HARDWARE ? a.fma(P, 1f) : a.mul(P).add(1f));
			FloatVector poly = CpuFma.HARDWARE
					? t.fma(A5, A4).fma(t, FloatVector.broadcast(F, A3)).fma(t, FloatVector.broadcast(F, A2))
							.fma(t, FloatVector.broadcast(F, A1)).mul(t)
					: t.mul(A5).add(A4).mul(t).add(A3).mul(t).add(A2).mul(t).add(A1).mul(t);
			FloatVector erfAbs = FloatVector.broadcast(F, 1f).sub(poly.mul(EncoderMath.expLanes(a.mul(a).neg())));
			// erf(x) = sign(x) erf(|x|);  gelu = x/2 (1 + erf)
			FloatVector erf = erfAbs.blend(erfAbs.neg(), x.compare(VectorOperators.LT, 0f));
			x.mul(0.5f).mul(erf.add(1f)).intoArray(row, j);
		}
		for (; j < row.length; j++)
			row[j] = exact(row[j]);
	}

	/** One value of {@link #exactInPlace}, step for step. */
	static float exact(float x) {
		float a = Math.abs(x * INV_SQRT2);
		float t = 1f / CpuFma.fma(a, P, 1f);
		float poly = CpuFma.fma(CpuFma.fma(CpuFma.fma(CpuFma.fma(t, A5, A4), t, A3), t, A2), t, A1) * t;
		float erfAbs = 1f - poly * EncoderMath.expScalar(-(a * a));
		return 0.5f * x * (1f + (x < 0f ? -erfAbs : erfAbs));
	}
}
