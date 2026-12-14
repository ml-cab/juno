package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@DisplayName("Adapter profile and dataset report on unit vectors")
class LoraProfileTest {

	@TempDir
	Path dir;

	/** Unit vector near axis {@code axis} of a 64-wide space, with a little seeded noise. */
	static final int DIM = 64;
	static final double NOISE = 0.045;

	static float[] near(int axis, Random rnd, double noise) {
		float[] v = new float[DIM];
		v[axis] = 1f;
		for (int i = 0; i < v.length; i++)
			v[i] += (float) (rnd.nextGaussian() * noise);
		return unit(v);
	}

	static float[] unit(float[] v) {
		double s = 0;
		for (float x : v)
			s += x * x;
		float n = (float) Math.sqrt(s);
		float[] u = new float[v.length];
		for (int i = 0; i < v.length; i++)
			u[i] = v[i] / n;
		return u;
	}

	/** 12 examples on axis 0, 12 on axis 1, example 3 duplicated as example 24, one outlier on axis 7. */
	static List<float[]> fixture() {
		Random rnd = new Random(7);
		List<float[]> vs = new ArrayList<>();
		for (int i = 0; i < 12; i++)
			vs.add(near(0, rnd, NOISE));
		for (int i = 0; i < 12; i++)
			vs.add(near(1, rnd, NOISE));
		vs.add(vs.get(3).clone()); // 24: the planted duplicate of 3
		vs.add(near(7, rnd, 0.01)); // 25: the planted outlier
		return vs;
	}

	static List<String> texts(int n) {
		List<String> t = new ArrayList<>();
		for (int i = 0; i < n; i++)
			t.add("example " + i);
		return t;
	}

	@Test
	@DisplayName("profile: unit centroid, spread mean equals the mean cosine to the centroid, p10 below it")
	void profileOfVectors() {
		List<float[]> vs = fixture();
		LoraProfile p = LoraProfile.of("enc", "enc.gguf", "", vs);
		assertThat(p.exampleCount()).isEqualTo(26);
		assertThat(p.dimensions()).isEqualTo(DIM);
		double norm = 0;
		for (float c : p.centroid())
			norm += c * c;
		assertThat(Math.sqrt(norm)).isCloseTo(1.0, within(1e-5));
		double meanCos = 0;
		for (float[] v : vs)
			meanCos += LoraProfile.dot(v, p.centroid());
		meanCos /= vs.size();
		assertThat(p.spreadMean()).isCloseTo(meanCos, within(1e-5));
		assertThat(p.spreadP10()).isLessThan(p.spreadMean());
	}

	@Test
	@DisplayName("profile: merging two halves gives the centroid and spread mean of the whole; p10 is the lower one")
	void mergeIsExactForCentroidAndMean() {
		List<float[]> vs = fixture();
		LoraProfile whole = LoraProfile.of("enc", "enc.gguf", "", vs);
		LoraProfile a = LoraProfile.of("enc", "enc.gguf", "", vs.subList(0, 10));
		LoraProfile b = LoraProfile.of("enc", "enc.gguf", "", vs.subList(10, vs.size()));
		LoraProfile m = a.merge(b);
		assertThat(m.exampleCount()).isEqualTo(26);
		for (int i = 0; i < DIM; i++)
			assertThat(m.centroid()[i]).isCloseTo(whole.centroid()[i], within(1e-5f));
		assertThat(m.spreadMean()).isCloseTo(whole.spreadMean(), within(1e-5));
		assertThat(m.spreadP10()).isEqualTo(Math.min(a.spreadP10(), b.spreadP10()));
	}

	@Test
	@DisplayName("profile: JSON round trip; a profile from another encoder is refused")
	void roundTripAndEncoderCheck() throws Exception {
		LoraProfile p = LoraProfile.of("all-minilm-l6-v2", "all-MiniLM-L6-v2-Q8_0.gguf", "", fixture());
		Path f = LoraProfile.pathFor(dir.resolve("support.lora"));
		assertThat(f.getFileName().toString()).isEqualTo("support.profile.json");
		p.write(f);
		LoraProfile back = LoraProfile.read(f);
		assertThat(back.encoderId()).isEqualTo("all-minilm-l6-v2");
		assertThat(back.centroid()).containsExactly(p.centroid());
		assertThat(back.spreadP10()).isEqualTo(p.spreadP10());

		float[] q = near(0, new Random(1), 0.0);
		assertThat(back.cosine("all-minilm-l6-v2", q)).isCloseTo(LoraProfile.dot(q, p.centroid()), within(1e-6));
		assertThatThrownBy(() -> back.cosine("bge-small-en-v1.5", q)).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("all-minilm-l6-v2").hasMessageContaining("bge-small-en-v1.5");
		assertThatThrownBy(() -> back.cosine("all-minilm-l6-v2", new float[384]))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("384");
	}

	@Test
	@DisplayName("profile: a file that is not a profile is refused with its path")
	void notAProfile() throws Exception {
		Path f = dir.resolve("x.profile.json");
		Files.writeString(f, "{\"format\":\"something-else\"}");
		assertThatThrownBy(() -> LoraProfile.read(f)).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining(f.toString());
	}

	@Test
	@DisplayName("report, cosine 0.95: the planted duplicate is the only pair; the outlier is below p10")
	void reportFindsPlantedDuplicateAndOutlier() {
		List<float[]> vs = fixture();
		LoraDatasetReport r = LoraDatasetReport.of("enc", texts(vs.size()), vs, LoraProfileOptions.defaults());
		assertThat(r.duplicates()).hasSize(1);
		assertThat(r.duplicates().get(0).first()).isEqualTo(3);
		assertThat(r.duplicates().get(0).second()).isEqualTo(24);
		assertThat(r.duplicates().get(0).cosine()).isCloseTo(1.0, within(1e-5));
		assertThat(r.outliers()).extracting(LoraDatasetReport.Outlier::index).contains(25);
		assertThat(r.outliers().size()).isLessThanOrEqualTo(3); // below p10 of 26 examples
	}

	@Test
	@DisplayName("report, groups:0.8: two topic groups and the outlier alone")
	void groupsClusters() {
		List<float[]> vs = fixture();
		LoraDatasetReport r = LoraDatasetReport.of("enc", texts(vs.size()), vs,
				LoraProfileOptions.defaults().withClusters("groups:0.8"));
		assertThat(r.groupThreshold()).isEqualTo(0.8);
		assertThat(r.clusters()).extracting(LoraDatasetReport.Cluster::size).containsExactly(13, 12, 1);
		assertThat(r.clusters().get(2).representative()).isEqualTo(25);
	}

	@Test
	@DisplayName("report, groups:auto: the threshold is the set's 75th-percentile pairwise cosine")
	void autoGroups() {
		List<float[]> vs = fixture();
		LoraDatasetReport r = LoraDatasetReport.of("enc", texts(vs.size()), vs, LoraProfileOptions.defaults());
		List<Double> pc = new ArrayList<>();
		for (int i = 0; i < vs.size(); i++)
			for (int j = i + 1; j < vs.size(); j++)
				pc.add(LoraProfile.dot(vs.get(i), vs.get(j)));
		java.util.Collections.sort(pc);
		assertThat(r.groupThreshold()).isEqualTo(pc.get((int) Math.floor(0.75 * (pc.size() - 1))));
		assertThat(r.clusters().stream().mapToInt(LoraDatasetReport.Cluster::size).sum()).isEqualTo(26);
	}

	@Test
	@DisplayName("report, k-means k=2, seeded: the same clusters on every run, sizes sum to the examples")
	void kmeansClusters() {
		List<float[]> vs = fixture();
		LoraProfileOptions o = LoraProfileOptions.defaults().withClusters("kmeans:2").withSeed(42);
		LoraDatasetReport r1 = LoraDatasetReport.of("enc", texts(vs.size()), vs, o);
		LoraDatasetReport r2 = LoraDatasetReport.of("enc", texts(vs.size()), vs, o);
		assertThat(r1.clusters()).hasSize(2);
		assertThat(r1.clusters().stream().mapToInt(LoraDatasetReport.Cluster::size).sum()).isEqualTo(26);
		assertThat(r1.clusters()).isEqualTo(r2.clusters());
		assertThat(r1.clusters().get(0).size()).isGreaterThanOrEqualTo(12);
	}

	@Test
	@DisplayName("report, top:3: the three most similar pairs whatever their cosine, most similar first")
	void topKDuplicates() {
		List<float[]> vs = fixture();
		LoraProfileOptions o = LoraProfileOptions.defaults().withDuplicates("top:3");
		LoraDatasetReport r = LoraDatasetReport.of("enc", texts(vs.size()), vs, o);
		assertThat(r.duplicates()).hasSize(3);
		assertThat(r.duplicates().get(0).first()).isEqualTo(3);
		assertThat(r.duplicates().get(0).second()).isEqualTo(24);
		assertThat(r.duplicates().get(1).cosine()).isLessThanOrEqualTo(r.duplicates().get(0).cosine());
		assertThat(r.duplicates().get(2).cosine()).isLessThanOrEqualTo(r.duplicates().get(1).cosine());
	}

	@Test
	@DisplayName("report: JSON written beside the adapter carries the texts of the pairs and outliers")
	void reportJson() throws Exception {
		List<float[]> vs = fixture();
		LoraDatasetReport r = LoraDatasetReport.of("enc", texts(vs.size()), vs, LoraProfileOptions.defaults());
		Path f = LoraDatasetReport.pathFor(dir.resolve("support.lora"));
		assertThat(f.getFileName().toString()).isEqualTo("support.dataset-report.json");
		r.write(f);
		String json = Files.readString(f);
		assertThat(json).contains("\"encoder\" : \"enc\"").contains("example 24").contains("example 25")
				.contains("\"duplicates\" : \"cosine:0.95\"").contains("\"clusters\" : \"groups:auto\"").contains("\"groupThreshold\"");
	}

	@Test
	@DisplayName("options: cosine:F, top:K, groups:F and kmeans:K parse; anything else names the flag")
	void options() {
		assertThat(LoraProfileOptions.defaults().duplicates()).isEqualTo("cosine:0.95");
		assertThat(LoraProfileOptions.defaults().clusters()).isEqualTo("groups:auto");
		assertThat(LoraProfileOptions.defaults().withClusters("groups:0.8").groupThreshold()).isEqualTo(0.8);
		assertThat(LoraProfileOptions.defaults().withClusters("groups:0.8").withClusters("groups:auto").groupThreshold())
				.isNaN();
		assertThat(LoraProfileOptions.defaults().withDuplicates("cosine:0.9").duplicateThreshold()).isEqualTo(0.9);
		assertThat(LoraProfileOptions.defaults().withDuplicates("top:20").duplicateTop()).isEqualTo(20);
		assertThat(LoraProfileOptions.defaults().withClusters("kmeans:5").kmeansK()).isEqualTo(5);
		assertThatThrownBy(() -> LoraProfileOptions.defaults().withDuplicates("cosine:1.5"))
				.hasMessageContaining("--profile-duplicates");
		assertThatThrownBy(() -> LoraProfileOptions.defaults().withDuplicates("top:0"))
				.hasMessageContaining("--profile-duplicates");
		assertThatThrownBy(() -> LoraProfileOptions.defaults().withClusters("dbscan:3"))
				.hasMessageContaining("--profile-clusters");
		assertThatThrownBy(() -> LoraProfileOptions.defaults().withClusters("kmeans:0"))
				.hasMessageContaining("--profile-clusters");
	}
}
