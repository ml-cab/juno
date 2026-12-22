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
package cab.ml.juno.retrieval;

/** Small vector helpers shared by the indexes and by applications that compare vectors themselves. */
public final class Vectors {

	private Vectors() {
	}

	/** The dot product; the cosine for unit vectors. */
	public static double dot(float[] a, float[] b) {
		if (a.length != b.length)
			throw new IllegalArgumentException("vectors of " + a.length + " and " + b.length + " values");
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += a[i] * b[i];
		return s;
	}

	/** The vector scaled to length 1; a zero vector stays zero. */
	public static float[] unit(float[] v) {
		double n = 0;
		for (float x : v)
			n += (double) x * x;
		n = Math.sqrt(n);
		float[] out = new float[v.length];
		if (n == 0)
			return out;
		for (int i = 0; i < v.length; i++)
			out[i] = (float) (v[i] / n);
		return out;
	}

	/** Refuses to compare vectors of two different embedding models: their spaces are unrelated. */
	public static void requireSameModel(String expected, String actual) {
		if (!expected.equals(actual))
			throw new IllegalArgumentException("vectors of " + actual + " do not compare with vectors of " + expected
					+ ": embed with " + expected);
	}
}
