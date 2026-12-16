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

import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

@DisplayName("EncoderGemm")
class EncoderGemmTest {

	static float[][] gauss(Random r, int n, int m) {
		float[][] a = new float[n][m];
		for (float[] row : a)
			for (int i = 0; i < m; i++)
				row[i] = (float) r.nextGaussian();
		return a;
	}

	@ParameterizedTest(name = "{0} rows x {1} cols, batch {2}")
	@CsvSource({ "768, 768, 67", "7, 37, 5", "1, 8, 1", "13, 1031, 130", "3072, 768, 3" })
	@DisplayName("matches a double reference, every output the same alone, in any batch position, at any thread count")
	void exactAndPositionFree(int rows, int cols, int batch) {
		Random r = new Random(rows * 31L + cols);
		float[][] wm = gauss(r, rows, cols);
		float[] wd = new float[rows * cols];
		for (int o = 0; o < rows; o++)
			System.arraycopy(wm[o], 0, wd, o * cols, cols);
		EncoderWeight w = new EncoderWeight(wd, rows, cols);
		float[] bias = gauss(r, 1, rows)[0];
		float[][] x = gauss(r, batch, cols);
		float[][] y = EncoderGemm.linear(w, x, bias);
		double worst = 0;
		for (int b = 0; b < batch; b++)
			for (int o = 0; o < rows; o++) {
				double ref = bias[o];
				for (int i = 0; i < cols; i++)
					ref += (double) wm[o][i] * x[b][i];
				worst = Math.max(worst, Math.abs(y[b][o] - ref) / Math.sqrt(cols));
			}
		assertThat(worst).as("error per sqrt(cols)").isLessThan(1e-5);
		for (int b = 0; b < batch; b++)
			assertThat(EncoderGemm.linear(w, new float[][] { x[b] }, bias)[0]).as("row " + b + " alone")
					.containsExactly(y[b]);
		if (batch > 1) {
			float[][] rev = new float[batch][];
			for (int b = 0; b < batch; b++)
				rev[b] = x[batch - 1 - b];
			float[][] yr = EncoderGemm.linear(w, rev, bias);
			for (int b = 0; b < batch; b++)
				assertThat(yr[batch - 1 - b]).as("row " + b + " reversed").containsExactly(y[b]);
		}
		int threads = CpuThreads.threads();
		try {
			CpuThreads.setThreads(1);
			float[][] one = EncoderGemm.linear(w, x, bias);
			for (int b = 0; b < batch; b++)
				assertThat(one[b]).as("row " + b + " on one thread").containsExactly(y[b]);
		} finally {
			CpuThreads.setThreads(threads);
		}
		assertThat(EncoderGemm.linear(w, new float[0][], bias)).isEmpty();
	}

	@org.junit.jupiter.api.Test
	@DisplayName("the first call gives the bits of a call after JIT compilation")
	void coldEqualsWarm() {
		Random r = new Random(5);
		int rows = 24, cols = 40, batch = 6; // cols not a multiple of the lanes: the scalar tail runs too
		float[][] wm = gauss(r, rows, cols);
		float[] wd = new float[rows * cols];
		for (int o = 0; o < rows; o++)
			System.arraycopy(wm[o], 0, wd, o * cols, cols);
		EncoderWeight w = new EncoderWeight(wd, rows, cols);
		float[][] x = gauss(r, batch, cols);
		float[][] cold = EncoderGemm.linear(w, x, null);
		float[][] warm = cold;
		for (int i = 0; i < 20_000; i++)
			warm = EncoderGemm.linear(w, x, null);
		for (int b = 0; b < batch; b++)
			assertThat(warm[b]).as("row " + b).containsExactly(cold[b]);
	}

	@org.junit.jupiter.api.Test
	@DisplayName("runs at vector speed on a CPU without fused multiply-add: a 768 x 768 product of 8 rows on one thread in under 1 s")
	void vectorSpeedWithoutHardwareFma() {
		// Without an FMA instruction the JDK computes FloatVector.fma and Math.fma exactly through BigDecimal, about a
		// thousand times slower: this product took about 6 s there, and a few milliseconds at vector speed.
		Random r = new Random(9);
		int rows = 768, cols = 768, batch = 8;
		float[][] wm = gauss(r, rows, cols);
		float[] wd = new float[rows * cols];
		for (int o = 0; o < rows; o++)
			System.arraycopy(wm[o], 0, wd, o * cols, cols);
		EncoderWeight w = new EncoderWeight(wd, rows, cols);
		float[][] x = gauss(r, batch, cols);
		int threads = CpuThreads.threads();
		try {
			CpuThreads.setThreads(1);
			for (int i = 0; i < 3; i++)
				EncoderGemm.linear(w, x, null);
			long t0 = System.nanoTime();
			EncoderGemm.linear(w, x, null);
			double seconds = (System.nanoTime() - t0) / 1e9;
			assertThat(seconds).as("seconds for one warm product (hardware FMA: %s)", CpuFma.HARDWARE).isLessThan(1.0);
		} finally {
			CpuThreads.setThreads(threads);
		}
	}
}
