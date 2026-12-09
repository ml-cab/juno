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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Encoder parity on real files: for every text of the fixed corpus, the reference token ids
 * ({@code resources/embeddings/<model-id>.ids.tsv}) are encoded and pooled with the file's own pooling, then
 * compared per text with two vectors computed on the same file:
 * <ul>
 * <li>{@code <model-id>.oracle.tsv}, an independent float64 implementation (weights dequantized exactly,
 * activations never rounded): cosine at least 0.9999 on the float-activation kernels
 * ({@code -Djuno.cpu.integerKernels=false}), which compute the same math, and at least 0.998 on the default
 * integer kernels, which round activations to 8 bits;</li>
 * <li>{@code <model-id>.vectors.tsv}, a second engine that also rounds activations for Q8_0 weights and sits
 * up to about 1e-3 from exact math: cosine at least 0.999 on either path.</li>
 * </ul>
 *
 * <p>The files are looked up in the model directory (system property {@code juno.models.dir}, else
 * {@code JUNO_MODELS_DIR}, else {@code ~/.cache/juno/models}) flat, as the model store keeps them; a missing file skips
 * its case.
 */
@DisplayName("Encoder parity on real embedding models")
class EncoderParityLiveTest {

	static final double MIN_COSINE_ORACLE_FLOAT_KERNELS = 0.9999;
	static final double MIN_COSINE_ORACLE_INTEGER_KERNELS = 0.998;
	static final double MIN_COSINE_SECOND_ENGINE = 0.999;

	static Path modelsDir() {
		String p = System.getProperty("juno.models.dir");
		if (p == null || p.isBlank())
			p = System.getenv("JUNO_MODELS_DIR");
		if (p == null || p.isBlank())
			return Path.of(System.getProperty("user.home"), ".cache", "juno", "models");
		return Path.of(p);
	}

	static Map<String, String> tsv(String resource) throws IOException {
		Map<String, String> out = new LinkedHashMap<>();
		try (InputStream in = EncoderParityLiveTest.class.getResourceAsStream("/embeddings/" + resource)) {
			assertThat(in).as(resource).isNotNull();
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
				if (line.isEmpty())
					continue;
				int tab = line.indexOf('\t');
				out.put(line.substring(0, tab), line.substring(tab + 1));
			}
		}
		return out;
	}

	static double cosine(float[] a, double[] b) {
		double dot = 0, na = 0, nb = 0;
		for (int i = 0; i < a.length; i++) {
			dot += a[i] * b[i];
			na += (double) a[i] * a[i];
			nb += b[i] * b[i];
		}
		return dot / Math.sqrt(na * nb);
	}

	static double[] vector(Map<String, String> tsv, String textId, String pooling, int dim) {
		String[] cols = tsv.get(textId).split("\t");
		assertThat(cols[0]).as(textId + " pooling").isEqualTo(pooling);
		double[] v = Arrays.stream(cols[1].split(",")).mapToDouble(Double::parseDouble).toArray();
		assertThat(v.length).as(textId + " dimensions").isEqualTo(dim);
		return v;
	}

	@ParameterizedTest(name = "{0}")
	@CsvSource({ "nomic-embed-text-v1.5, nomic-embed-text-v1.5.Q8_0.gguf, mean",
			"bge-small-en-v1.5, bge-small-en-v1.5-q8_0.gguf, cls",
			"all-minilm-l6-v2, all-MiniLM-L6-v2-Q8_0.gguf, mean" })
	void vectorsMatchReference(String modelId, String relativeFile, String pooling) throws Exception {
		Path file = modelsDir().resolve(relativeFile);
		assumeTrue(Files.exists(file), "model file not present: " + file);
		TextEncoder enc = TextEncoders.load(file);
		assertThat(enc.config().pooling()).isEqualTo(PoolingMode.parse(pooling));
		Map<String, String> ids = tsv(modelId + ".ids.tsv");
		Map<String, String> oracle = tsv(modelId + ".oracle.tsv");
		Map<String, String> second = tsv(modelId + ".vectors.tsv");
		double minOracle = 1, minSecond = 1;
		String worstOracle = "", worstSecond = "";
		for (Map.Entry<String, String> e : ids.entrySet()) {
			int[] tok = Arrays.stream(e.getValue().split(",")).mapToInt(Integer::parseInt).toArray();
			float[] got = EmbeddingPooling.pool(enc.encode(tok), enc.config().pooling());
			double co = cosine(got, vector(oracle, e.getKey(), pooling, got.length));
			double cs = cosine(got, vector(second, e.getKey(), pooling, got.length));
			String where = e.getKey() + " (" + tok.length + " tokens)";
			if (co < minOracle) {
				minOracle = co;
				worstOracle = where;
			}
			if (cs < minSecond) {
				minSecond = cs;
				worstSecond = where;
			}
		}
		// The whole corpus as one batch: every input gets exactly what it got alone.
		java.util.List<int[]> all = ids.values().stream()
				.map(csv -> Arrays.stream(csv.split(",")).mapToInt(Integer::parseInt).toArray()).toList();
		java.util.List<float[][]> batch = enc.encodeBatch(all);
		for (int b = 0; b < all.size(); b++) {
			float[][] alone = enc.encode(all.get(b));
			for (int i = 0; i < alone.length; i++)
				assertThat(batch.get(b)[i]).as(modelId + " batch input " + b + " row " + i).containsExactly(alone[i]);
		}
		System.out.printf("%s over %d texts (%s kernels): min cosine %.6f vs float64 oracle (%s), %.6f vs second engine (%s)%n",
				modelId, ids.size(), CpuKernelSelection.integerMatVec(8) ? "integer" : "float", minOracle, worstOracle,
				minSecond, worstSecond);
		boolean integer = CpuKernelSelection.integerMatVec(8);
		assertThat(minOracle).as(modelId + " vs oracle (" + (integer ? "integer" : "float") + " kernels), worst " + worstOracle)
				.isGreaterThanOrEqualTo(integer ? MIN_COSINE_ORACLE_INTEGER_KERNELS : MIN_COSINE_ORACLE_FLOAT_KERNELS);
		assertThat(minSecond).as(modelId + " vs second engine, worst " + worstSecond)
				.isGreaterThanOrEqualTo(MIN_COSINE_SECOND_ENGINE);
	}

	@org.junit.jupiter.api.Test
	@DisplayName("nomic-bert: the adjacent RoPE pairing loads and gives wrong vectors, so the layout is not a choice")
	void nomicAdjacentPairingIsWrong() throws Exception {
		Path file = modelsDir().resolve("nomic-embed-text-v1.5.Q8_0.gguf");
		assumeTrue(Files.exists(file), "model file not present: " + file);
		TextEncoder wrong;
		try (GgufReader r = GgufReader.open(file)) {
			wrong = new NomicBertEncoderHandler(r, EncoderConfig.from(r), RopePairing.ADJACENT);
		}
		String id = "c02";
		int[] tok = Arrays.stream(tsv("nomic-embed-text-v1.5.ids.tsv").get(id).split(",")).mapToInt(Integer::parseInt).toArray();
		float[] got = EmbeddingPooling.pool(wrong.encode(tok), PoolingMode.MEAN);
		double c = cosine(got, vector(tsv("nomic-embed-text-v1.5.oracle.tsv"), id, "mean", got.length));
		System.out.printf("nomic-embed-text-v1.5 with adjacent pairing: cosine %.4f vs oracle on %s%n", c, id);
		assertThat(c).isLessThan(0.99);
	}
}
