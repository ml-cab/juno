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
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Random;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

/**
 * A training set as an embedding model sees it, before training: near-duplicate pairs, outliers (examples whose
 * cosine to the set's centroid is below the set's p10) and cluster sizes. Written as
 * {@code <adapter>.dataset-report.json} beside the adapter and printed by {@code ./juno lora}.
 *
 * @param texts          examples in the order given; indices in the lists refer to it
 * @param groupThreshold the threshold the groups used (resolved for {@code groups:auto}); NaN for k-means
 */
public record LoraDatasetReport(String encoderId, List<String> texts, LoraProfileOptions options, double p10,
		double groupThreshold, List<Pair> duplicates, List<Outlier> outliers, List<Cluster> clusters) {

	/** Two examples, {@code first < second}, and their cosine. */
	public record Pair(int first, int second, double cosine) {
	}

	/** An example below the set's p10 and its cosine to the set's centroid. */
	public record Outlier(int index, double cosine) {
	}

	/** A cluster's size and the member closest to its centroid. */
	public record Cluster(int size, int representative) {
	}

	private static final ObjectMapper JSON = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
	private static final int KMEANS_MAX_ITERATIONS = 100;

	/**
	 * @param vectors unit vectors of {@code texts}, same order
	 */
	public static LoraDatasetReport of(String encoderId, List<String> texts, List<float[]> vectors,
			LoraProfileOptions options) {
		if (texts.size() != vectors.size())
			throw new IllegalArgumentException(texts.size() + " texts and " + vectors.size() + " vectors");
		LoraProfile set = LoraProfile.of(encoderId, "", "", vectors);
		List<Outlier> outliers = new ArrayList<>();
		for (int i = 0; i < vectors.size(); i++) {
			double c = LoraProfile.dot(vectors.get(i), set.centroid());
			if (c < set.spreadP10())
				outliers.add(new Outlier(i, c));
		}
		outliers.sort(Comparator.comparingDouble(Outlier::cosine).thenComparingInt(Outlier::index));
		double threshold = options.clustersKmeans() ? Double.NaN
				: Double.isNaN(options.groupThreshold()) ? autoGroupThreshold(vectors) : options.groupThreshold();
		List<Cluster> clusters = options.clustersKmeans() ? kmeans(vectors, options.kmeansK(), options.seed())
				: groups(vectors, threshold);
		return new LoraDatasetReport(encoderId, List.copyOf(texts), options, set.spreadP10(), threshold,
				duplicates(vectors, options), List.copyOf(outliers), clusters);
	}

	/** The set's {@link LoraProfileOptions#AUTO_GROUP_PERCENTILE} pairwise cosine (nearest rank). */
	static double autoGroupThreshold(List<float[]> v) {
		int n = v.size();
		if (n < 2)
			return 1.0;
		double[] pc = new double[n * (n - 1) / 2];
		int k = 0;
		for (int i = 0; i < n; i++)
			for (int j = i + 1; j < n; j++)
				pc[k++] = LoraProfile.dot(v.get(i), v.get(j));
		java.util.Arrays.sort(pc);
		return pc[(int) Math.floor(LoraProfileOptions.AUTO_GROUP_PERCENTILE * (pc.length - 1))];
	}

	private static final Comparator<Pair> MOST_SIMILAR_FIRST = Comparator.comparingDouble(Pair::cosine).reversed()
			.thenComparingInt(Pair::first).thenComparingInt(Pair::second);

	static List<Pair> duplicates(List<float[]> v, LoraProfileOptions o) {
		int n = v.size();
		if (o.duplicatesTopK()) {
			PriorityQueue<Pair> top = new PriorityQueue<>(MOST_SIMILAR_FIRST.reversed());
			for (int i = 0; i < n; i++)
				for (int j = i + 1; j < n; j++) {
					top.add(new Pair(i, j, LoraProfile.dot(v.get(i), v.get(j))));
					if (top.size() > o.duplicateTop())
						top.poll();
				}
			List<Pair> out = new ArrayList<>(top);
			out.sort(MOST_SIMILAR_FIRST);
			return List.copyOf(out);
		}
		List<Pair> out = new ArrayList<>();
		for (int i = 0; i < n; i++)
			for (int j = i + 1; j < n; j++) {
				double c = LoraProfile.dot(v.get(i), v.get(j));
				if (c >= o.duplicateThreshold())
					out.add(new Pair(i, j, c));
			}
		out.sort(MOST_SIMILAR_FIRST);
		return List.copyOf(out);
	}

	/** Each example, in order, joins the closest group it reaches at cosine >= threshold, else starts one. */
	static List<Cluster> groups(List<float[]> v, double threshold) {
		List<double[]> sums = new ArrayList<>();
		List<float[]> centroids = new ArrayList<>();
		int[] assign = new int[v.size()];
		for (int i = 0; i < v.size(); i++) {
			int best = -1;
			double bestCos = threshold;
			for (int g = 0; g < centroids.size(); g++) {
				double c = LoraProfile.dot(v.get(i), centroids.get(g));
				if (c >= bestCos) {
					best = g;
					bestCos = c;
				}
			}
			if (best < 0) {
				best = sums.size();
				sums.add(new double[v.get(i).length]);
				centroids.add(null);
			}
			double[] s = sums.get(best);
			for (int k = 0; k < s.length; k++)
				s[k] += v.get(i)[k];
			centroids.set(best, LoraProfile.unit(s));
			assign[i] = best;
		}
		return clusters(v, assign, centroids);
	}

	/** Spherical k-means (cosine), k-means++ seeding from {@code seed}; empty clusters are dropped. */
	static List<Cluster> kmeans(List<float[]> v, int k, long seed) {
		List<float[]> centroids = new ArrayList<>();
		int[] assign = kmeansAssign(v, k, seed, centroids);
		return clusters(v, assign, centroids);
	}

	/** Spherical k-means assignment; {@code centroidsOut} receives the final centroids. */
	static int[] kmeansAssign(List<float[]> v, int k, long seed, List<float[]> centroidsOut) {
		int n = v.size();
		k = Math.min(k, n);
		Random rnd = new Random(seed);
		List<float[]> centroids = new ArrayList<>();
		centroids.add(v.get(rnd.nextInt(n)));
		double[] dist = new double[n];
		while (centroids.size() < k) {
			double total = 0;
			for (int i = 0; i < n; i++) {
				double best = Double.MAX_VALUE;
				for (float[] c : centroids)
					best = Math.min(best, 1 - LoraProfile.dot(v.get(i), c));
				dist[i] = Math.max(0, best);
				total += dist[i];
			}
			int pick = 0;
			if (total > 0) {
				double r = rnd.nextDouble() * total;
				for (pick = 0; pick < n - 1; pick++) {
					r -= dist[pick];
					if (r < 0)
						break;
				}
			} else
				pick = rnd.nextInt(n);
			centroids.add(v.get(pick));
		}
		int[] assign = new int[n];
		java.util.Arrays.fill(assign, -1);
		for (int it = 0; it < KMEANS_MAX_ITERATIONS; it++) {
			boolean changed = false;
			for (int i = 0; i < n; i++) {
				int best = 0;
				double bestCos = -2;
				for (int c = 0; c < k; c++) {
					double cos = LoraProfile.dot(v.get(i), centroids.get(c));
					if (cos > bestCos) {
						best = c;
						bestCos = cos;
					}
				}
				if (assign[i] != best) {
					assign[i] = best;
					changed = true;
				}
			}
			if (!changed)
				break;
			for (int c = 0; c < k; c++) {
				double[] s = new double[v.get(0).length];
				boolean any = false;
				for (int i = 0; i < n; i++)
					if (assign[i] == c) {
						any = true;
						for (int d = 0; d < s.length; d++)
							s[d] += v.get(i)[d];
					}
				if (any)
					centroids.set(c, LoraProfile.unit(s));
			}
		}
		centroidsOut.addAll(centroids);
		return assign;
	}

	private static List<Cluster> clusters(List<float[]> v, int[] assign, List<float[]> centroids) {
		List<Cluster> out = new ArrayList<>();
		for (int c = 0; c < centroids.size(); c++) {
			int size = 0;
			int rep = -1;
			double repCos = -2;
			for (int i = 0; i < v.size(); i++)
				if (assign[i] == c) {
					size++;
					double cos = LoraProfile.dot(v.get(i), centroids.get(c));
					if (cos > repCos) {
						rep = i;
						repCos = cos;
					}
				}
			if (size > 0)
				out.add(new Cluster(size, rep));
		}
		out.sort(Comparator.comparingInt(Cluster::size).reversed().thenComparingInt(Cluster::representative));
		return List.copyOf(out);
	}

	/** {@code <adapter stem>.dataset-report.json} beside {@code adapter}. */
	public static Path pathFor(Path adapter) {
		return LoraProfile.sibling(adapter, ".dataset-report.json");
	}

	public void write(Path file) throws IOException {
		ObjectNode root = JSON.createObjectNode();
		root.put("encoder", encoderId);
		root.put("exampleCount", texts.size());
		root.put("duplicates", options.duplicates());
		root.put("clusters", options.clusters());
		if (!Double.isNaN(groupThreshold))
			root.put("groupThreshold", groupThreshold);
		root.put("p10", p10);
		ArrayNode d = root.putArray("nearDuplicates");
		for (Pair p : duplicates) {
			ObjectNode o = d.addObject();
			o.put("first", p.first());
			o.put("second", p.second());
			o.put("cosine", p.cosine());
			o.put("firstText", texts.get(p.first()));
			o.put("secondText", texts.get(p.second()));
		}
		ArrayNode ol = root.putArray("outliers");
		for (Outlier x : outliers) {
			ObjectNode o = ol.addObject();
			o.put("index", x.index());
			o.put("cosine", x.cosine());
			o.put("text", texts.get(x.index()));
		}
		ArrayNode cl = root.putArray("clusterSizes");
		for (Cluster c : clusters) {
			ObjectNode o = cl.addObject();
			o.put("size", c.size());
			o.put("representative", c.representative());
			o.put("text", texts.get(c.representative()));
		}
		Path parent = file.toAbsolutePath().getParent();
		if (parent != null)
			Files.createDirectories(parent);
		JSON.writeValue(file.toFile(), root);
	}

	/** Console lines: counts, then at most {@code max} entries of each list, texts shortened. */
	public List<String> summary(int max) {
		List<String> lines = new ArrayList<>();
		lines.add("Dataset report (" + encoderId + "): " + texts.size() + " examples, " + duplicates.size()
				+ " near-duplicate pair(s) [" + options.duplicates() + "], " + outliers.size() + " outlier(s) below p10 "
				+ String.format(java.util.Locale.ROOT, "%.3f", p10) + ", " + clusters.size() + " cluster(s) ["
				+ options.clusters() + (options.clusters().equals("groups:auto")
						? String.format(java.util.Locale.ROOT, " = %.3f", groupThreshold) : "")
				+ "]");
		for (int i = 0; i < Math.min(max, duplicates.size()); i++) {
			Pair p = duplicates.get(i);
			lines.add(String.format(java.util.Locale.ROOT, "  duplicate %.3f  #%d %s  ~  #%d %s", p.cosine(), p.first(),
					shorten(texts.get(p.first())), p.second(), shorten(texts.get(p.second()))));
		}
		for (int i = 0; i < Math.min(max, outliers.size()); i++) {
			Outlier o = outliers.get(i);
			lines.add(String.format(java.util.Locale.ROOT, "  outlier   %.3f  #%d %s", o.cosine(), o.index(),
					shorten(texts.get(o.index()))));
		}
		StringBuilder sizes = new StringBuilder("  cluster sizes:");
		for (Cluster c : clusters)
			sizes.append(' ').append(c.size());
		lines.add(sizes.toString());
		return lines;
	}

	private static String shorten(String s) {
		String one = s.replaceAll("\\s+", " ").strip();
		return one.length() <= 60 ? one : one.substring(0, 57) + "...";
	}
}
