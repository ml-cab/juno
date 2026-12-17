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

/**
 * How the dataset report finds near-duplicates and clusters.
 *
 * <ul>
 * <li>Duplicates ({@code --profile-duplicates}): {@code cosine:F} reports every pair at cosine &gt;= F (default
 * {@code cosine:0.95}); {@code top:K} reports the K most similar pairs whatever their cosine.</li>
 * <li>Clusters ({@code --profile-clusters}): {@code groups:F} puts each example, in order, into the closest group
 * whose centroid it reaches at cosine &gt;= F, else starts a group (deterministic, no K to choose);
 * {@code groups:auto} (the default) takes F from the set itself, its 75th-percentile pairwise cosine, because
 * embedding models differ in their baseline cosine; {@code kmeans:K} runs spherical k-means with K clusters from
 * {@link #seed()}.</li>
 * </ul>
 *
 * @param duplicates the duplicates spec as given, normalized ({@code cosine:0.95})
 * @param clusters       the clusters spec as given, normalized ({@code groups:auto})
 * @param groupThreshold the {@code groups:F} threshold; NaN for {@code groups:auto}
 * @param seed       k-means seed ({@code --lora-seed})
 */
public record LoraProfileOptions(String duplicates, double duplicateThreshold, int duplicateTop, String clusters,
		double groupThreshold, int kmeansK, long seed) {

	public static final String DEFAULT_DUPLICATES = "cosine:0.95";
	public static final String DEFAULT_CLUSTERS = "groups:auto";
	/** The pairwise-cosine percentile {@code groups:auto} uses as its threshold. */
	public static final double AUTO_GROUP_PERCENTILE = 0.75;

	public static LoraProfileOptions defaults() {
		return new LoraProfileOptions(DEFAULT_DUPLICATES, 0.95, 0, DEFAULT_CLUSTERS, Double.NaN, 0, 42L);
	}

	/** Whether duplicates are the top K pairs rather than every pair above a cosine. */
	public boolean duplicatesTopK() {
		return duplicateTop > 0;
	}

	/** Whether clusters come from k-means rather than threshold groups. */
	public boolean clustersKmeans() {
		return kmeansK > 0;
	}

	/** @throws IllegalArgumentException naming {@code --profile-duplicates} when the spec is not valid */
	public LoraProfileOptions withDuplicates(String spec) {
		String s = spec == null ? "" : spec.strip().toLowerCase(java.util.Locale.ROOT);
		try {
			if (s.startsWith("cosine:")) {
				double t = Double.parseDouble(s.substring(7));
				if (t > 0 && t <= 1)
					return new LoraProfileOptions("cosine:" + t, t, 0, clusters, groupThreshold, kmeansK, seed);
			} else if (s.startsWith("top:")) {
				int k = Integer.parseInt(s.substring(4));
				if (k >= 1)
					return new LoraProfileOptions("top:" + k, 0, k, clusters, groupThreshold, kmeansK, seed);
			}
		} catch (NumberFormatException e) {
			// fall through to the refusal
		}
		throw new IllegalArgumentException(
				"--profile-duplicates must be cosine:F with 0 < F <= 1, or top:K with K >= 1 (got " + spec + ")");
	}

	/** @throws IllegalArgumentException naming {@code --profile-clusters} when the spec is not valid */
	public LoraProfileOptions withClusters(String spec) {
		String s = spec == null ? "" : spec.strip().toLowerCase(java.util.Locale.ROOT);
		if (s.equals("groups:auto"))
			return new LoraProfileOptions(duplicates, duplicateThreshold, duplicateTop, "groups:auto", Double.NaN, 0,
					seed);
		try {
			if (s.startsWith("groups:")) {
				double t = Double.parseDouble(s.substring(7));
				if (t > 0 && t <= 1)
					return new LoraProfileOptions(duplicates, duplicateThreshold, duplicateTop, "groups:" + t, t, 0,
							seed);
			} else if (s.startsWith("kmeans:")) {
				int k = Integer.parseInt(s.substring(7));
				if (k >= 1)
					return new LoraProfileOptions(duplicates, duplicateThreshold, duplicateTop, "kmeans:" + k, 0, k,
							seed);
			}
		} catch (NumberFormatException e) {
			// fall through to the refusal
		}
		throw new IllegalArgumentException(
				"--profile-clusters must be groups:auto, groups:F with 0 < F <= 1, or kmeans:K with K >= 1 (got " + spec + ")");
	}

	public LoraProfileOptions withSeed(long newSeed) {
		return new LoraProfileOptions(duplicates, duplicateThreshold, duplicateTop, clusters, groupThreshold, kmeansK,
				newSeed);
	}
}
