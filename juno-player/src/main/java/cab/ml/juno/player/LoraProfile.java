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
package cab.ml.juno.player;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

/**
 * What an adapter knows, as an embedding model sees its training prompts: the unit-length centroid of the
 * examples' embeddings and how tightly they gather around it. Written as {@code <adapter>.profile.json} beside the
 * adapter, so requests can be routed to the adapter whose centroid is closest.
 *
 * <p>The spread mean is the mean cosine of the examples to the centroid, which equals the length of the mean of
 * their unit vectors; so two profiles of the same encoder merge exactly in centroid and mean. The p10 (the tenth
 * percentile cosine, nearest rank) does not merge; a merged profile keeps the lower of the two.
 *
 * @param encoderId   the id the encoder is served under (the model store's id, or the file name)
 * @param encoderFile the encoder's file name
 * @param prefix      the text put before every example and every routed prompt ({@code ""} for none)
 * @param centroid    unit length, {@link #dimensions()} values
 */
public record LoraProfile(String encoderId, String encoderFile, String prefix, int exampleCount, float[] centroid,
		double spreadMean, double spreadP10) {

	public static final String FORMAT = "juno-adapter-profile/1";
	private static final ObjectMapper JSON = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

	public int dimensions() {
		return centroid.length;
	}

	/** The profile of unit vectors {@code vectors} (at least one, all the same length). */
	public static LoraProfile of(String encoderId, String encoderFile, String prefix, List<float[]> vectors) {
		if (vectors.isEmpty())
			throw new IllegalArgumentException("a profile needs at least one example");
		int d = vectors.get(0).length;
		double[] sum = new double[d];
		for (float[] v : vectors) {
			if (v.length != d)
				throw new IllegalArgumentException("examples of different lengths: " + d + " and " + v.length);
			for (int i = 0; i < d; i++)
				sum[i] += v[i];
		}
		float[] c = unit(sum);
		double[] cos = new double[vectors.size()];
		double mean = 0;
		for (int i = 0; i < cos.length; i++) {
			cos[i] = dot(vectors.get(i), c);
			mean += cos[i];
		}
		return new LoraProfile(encoderId, encoderFile, prefix, vectors.size(), c, mean / cos.length, p10(cos));
	}

	/**
	 * This profile and {@code other} as one: exact count, centroid and spread mean; p10 the lower of the two.
	 *
	 * @throws IllegalArgumentException when they come from different encoders
	 */
	public LoraProfile merge(LoraProfile other) {
		requireEncoder(other.encoderId);
		if (other.dimensions() != dimensions())
			throw new IllegalArgumentException("profiles of " + dimensions() + " and " + other.dimensions()
					+ " dimensions do not merge");
		double[] sum = new double[dimensions()];
		addSum(sum, this);
		addSum(sum, other);
		int n = exampleCount + other.exampleCount;
		float[] c = unit(sum);
		double norm = 0;
		for (double s : sum)
			norm += s * s;
		return new LoraProfile(encoderId, encoderFile, prefix, n, c, Math.sqrt(norm) / n,
				Math.min(spreadP10, other.spreadP10));
	}

	private static void addSum(double[] sum, LoraProfile p) {
		double w = p.spreadMean * p.exampleCount; // the length of the sum of the unit vectors
		for (int i = 0; i < sum.length; i++)
			sum[i] += p.centroid[i] * w;
	}

	/**
	 * The cosine of {@code vector}, embedded by {@code encoderId}, to this adapter's centroid.
	 *
	 * @throws IllegalArgumentException when {@code encoderId} is not the profile's encoder or the length differs:
	 *                                  vectors of different models do not compare
	 */
	public double cosine(String encoderId, float[] vector) {
		requireEncoder(encoderId);
		if (vector.length != dimensions())
			throw new IllegalArgumentException("the vector has " + vector.length + " values; the profile was made by "
					+ this.encoderId + " with " + dimensions());
		return dot(vector, centroid);
	}

	/** @throws IllegalArgumentException when {@code id} is not the encoder this profile was made with */
	public void requireEncoder(String id) {
		if (!encoderId.equals(id))
			throw new IllegalArgumentException("the profile was made with " + encoderId + ", not " + id
					+ ": vectors of different models do not compare; use " + encoderId);
	}

	/** {@code <adapter stem>.profile.json} beside {@code adapter}. */
	public static Path pathFor(Path adapter) {
		return sibling(adapter, ".profile.json");
	}

	static Path sibling(Path adapter, String suffix) {
		String name = adapter.getFileName().toString();
		int dot = name.lastIndexOf('.');
		String stem = dot > 0 ? name.substring(0, dot) : name;
		Path parent = adapter.toAbsolutePath().getParent();
		return parent == null ? Path.of(stem + suffix) : parent.resolve(stem + suffix);
	}

	public void write(Path file) throws IOException {
		ObjectNode root = JSON.createObjectNode();
		root.put("format", FORMAT);
		ObjectNode enc = root.putObject("encoder");
		enc.put("id", encoderId);
		enc.put("file", encoderFile);
		enc.put("prefix", prefix);
		root.put("dimensions", dimensions());
		root.put("exampleCount", exampleCount);
		ObjectNode spread = root.putObject("spread");
		spread.put("mean", spreadMean);
		spread.put("p10", spreadP10);
		ArrayNode c = root.putArray("centroid");
		for (float x : centroid)
			c.add(x);
		Path parent = file.toAbsolutePath().getParent();
		if (parent != null)
			Files.createDirectories(parent);
		JSON.writeValue(file.toFile(), root);
	}

	/** @throws IllegalArgumentException naming the file when it is not an adapter profile */
	public static LoraProfile read(Path file) throws IOException {
		JsonNode root = JSON.readTree(file.toFile());
		if (root == null || !FORMAT.equals(root.path("format").asText()))
			throw new IllegalArgumentException(file + " is not an adapter profile (format " + FORMAT + ")");
		JsonNode c = root.path("centroid");
		float[] centroid = new float[c.size()];
		for (int i = 0; i < centroid.length; i++)
			centroid[i] = (float) c.get(i).asDouble();
		if (centroid.length == 0 || centroid.length != root.path("dimensions").asInt())
			throw new IllegalArgumentException(file + ": centroid length does not match dimensions");
		JsonNode enc = root.path("encoder");
		return new LoraProfile(enc.path("id").asText(), enc.path("file").asText(), enc.path("prefix").asText(""),
				root.path("exampleCount").asInt(), centroid, root.path("spread").path("mean").asDouble(),
				root.path("spread").path("p10").asDouble());
	}

	static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += a[i] * b[i];
		return s;
	}

	static float[] unit(double[] v) {
		double n = 0;
		for (double x : v)
			n += x * x;
		n = Math.sqrt(n);
		float[] u = new float[v.length];
		if (n == 0)
			return u;
		for (int i = 0; i < v.length; i++)
			u[i] = (float) (v[i] / n);
		return u;
	}

	/** The tenth-percentile value of {@code values}, nearest rank (the smallest when there are ten or fewer). */
	static double p10(double[] values) {
		double[] s = values.clone();
		Arrays.sort(s);
		return s[(int) Math.floor(0.1 * (s.length - 1))];
	}

	@Override
	public boolean equals(Object o) {
		return o instanceof LoraProfile p && encoderId.equals(p.encoderId) && encoderFile.equals(p.encoderFile)
				&& prefix.equals(p.prefix) && exampleCount == p.exampleCount && Arrays.equals(centroid, p.centroid)
				&& spreadMean == p.spreadMean && spreadP10 == p.spreadP10;
	}

	@Override
	public int hashCode() {
		return encoderId.hashCode() * 31 + Arrays.hashCode(centroid);
	}

	@Override
	public String toString() {
		return "LoraProfile[" + encoderId + ", " + exampleCount + " examples, " + dimensions() + " dims, spread mean "
				+ spreadMean + ", p10 " + spreadP10 + "]";
	}
}
