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
package cab.ml.juno.coordinator;

/**
 * Vector post-processing for {@code POST /v1/embeddings}: unit length (the default for every model), and the
 * truncation recipe behind {@code dimensions} for models trained to be truncated (Matryoshka training):
 * layer-normalize the full pooled vector without weights, keep the leading {@code dims} values, then scale to
 * unit length.
 */
public final class EmbeddingVectors {

	/** Layer-norm epsilon of the published truncation recipe. */
	static final double TRUNCATE_EPS = 1e-5;

	private EmbeddingVectors() {
	}

	/** A copy of {@code v} at unit L2 length; a zero vector is returned unchanged. */
	public static float[] normalize(float[] v) {
		double sum = 0;
		for (float f : v)
			sum += (double) f * f;
		float[] out = v.clone();
		if (sum == 0)
			return out;
		double inv = 1.0 / Math.sqrt(sum);
		for (int i = 0; i < out.length; i++)
			out[i] = (float) (out[i] * inv);
		return out;
	}

	/**
	 * The truncation recipe: layer norm over all of {@code v}, the first {@code dims} values, unit length.
	 *
	 * @throws IllegalArgumentException when {@code dims} is not in {@code [1, v.length]}
	 */
	public static float[] truncate(float[] v, int dims) {
		if (dims < 1 || dims > v.length)
			throw new IllegalArgumentException("dimensions " + dims + " is outside 1.." + v.length);
		double mean = 0;
		for (float f : v)
			mean += f;
		mean /= v.length;
		double var = 0;
		for (float f : v)
			var += (f - mean) * (f - mean);
		var /= v.length;
		double inv = 1.0 / Math.sqrt(var + TRUNCATE_EPS);
		float[] head = new float[dims];
		for (int i = 0; i < dims; i++)
			head[i] = (float) ((v[i] - mean) * inv);
		return normalize(head);
	}
}
