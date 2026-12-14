package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * The searched scales of {@link GgufKQuantEncoder} are the reason it exists beside the min/max encoders already in
 * the tree ({@link GgufKQuantCodec} for Q4_K, Q5_K and Q6_K, which merge uses; {@code LoraMerge.requantize} for Q2_K
 * and Q3_K): on the same weights, both decoded by {@link GgufReader}, its squared error is never the larger. The
 * weights are Gaussian with heavier-tailed rows, as trained matrices are.
 */
class GgufKQuantEncoderTest {

	@TempDir
	Path dir;

	private static final int ROWS = 32;
	private static final int COLS = 512;

	@ParameterizedTest
	@EnumSource(value = GgufQuantTarget.class, names = { "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K" })
	void searched_scales_err_no_more_than_the_min_max_encoder(GgufQuantTarget t) throws IOException {
		float[] w = weights(new Random(7));
		byte[] searched = new byte[(int) t.encodedBytes(w.length)];
		for (int r = 0; r < ROWS; r++) {
			float[] row = java.util.Arrays.copyOfRange(w, r * COLS, (r + 1) * COLS);
			GgufKQuantEncoder.encode(t, row, COLS, searched, (int) (r * t.encodedBytes(COLS)));
		}
		byte[] minMax = t == GgufQuantTarget.Q2_K || t == GgufQuantTarget.Q3_K
				? LoraMerge.requantize(w, t.type, COLS, ROWS)
				: GgufKQuantCodec.encode(w, t.type);

		double searchedError = squaredError(w, decode(t, searched, "searched"));
		double minMaxError = squaredError(w, decode(t, minMax, "minmax"));

		System.out.printf("%s squared error: searched %.6g, min/max %.6g, ratio %.4f%n", t, searchedError, minMaxError,
				searchedError / minMaxError);
		assertThat(searchedError).as(t + " searched against min/max").isLessThanOrEqualTo(minMaxError);
	}

	private float[] decode(GgufQuantTarget t, byte[] raw, String name) throws IOException {
		Path file = new SyntheticGguf().meta("general.architecture", "llama").raw(name, t.type, raw, COLS, ROWS)
				.write(dir.resolve(name + "-" + t + ".gguf"));
		try (GgufReader r = GgufReader.open(file, false)) {
			return r.tensor(name);
		}
	}

	/** Gaussian of scale 0.02; every fourth row Student-t like (a Gaussian over the root of a chi-square of 3). */
	private static float[] weights(Random rnd) {
		float[] w = new float[ROWS * COLS];
		for (int r = 0; r < ROWS; r++)
			for (int c = 0; c < COLS; c++) {
				double g = rnd.nextGaussian();
				if (r % 4 == 3) {
					double chi = 0;
					for (int k = 0; k < 3; k++) {
						double z = rnd.nextGaussian();
						chi += z * z;
					}
					g /= Math.sqrt(chi / 3);
				}
				w[r * COLS + c] = (float) (0.02 * g);
			}
		return w;
	}

	private static double squaredError(float[] expected, float[] actual) {
		double s = 0;
		for (int i = 0; i < expected.length; i++) {
			double d = actual[i] - expected[i];
			s += d * d;
		}
		return s;
	}
}
