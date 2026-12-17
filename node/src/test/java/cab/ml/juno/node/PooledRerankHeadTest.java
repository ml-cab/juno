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
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link SafeTensorsFile}, {@link PooledRerankHead} (the pooler read from the published weights beside a GGUF) and
 * the published JinaBERT ALiBi slopes.
 */
@DisplayName("PooledRerankHead and SafeTensorsFile")
class PooledRerankHeadTest {

	@TempDir
	Path dir;

	/** A safetensors file: name -> {dtype, shape..., values}. Values are encoded in the named dtype. */
	static Path safetensors(Path file, Map<String, Object[]> tensors) throws IOException {
		StringBuilder head = new StringBuilder("{\"__metadata__\":{\"format\":\"pt\"}");
		ByteArrayOutputStream data = new ByteArrayOutputStream();
		for (var e : tensors.entrySet()) {
			String dtype = (String) e.getValue()[0];
			long[] shape = (long[]) e.getValue()[1];
			float[] v = (float[]) e.getValue()[2];
			int w = dtype.equals("F32") ? 4 : 2;
			ByteBuffer b = ByteBuffer.allocate(v.length * w).order(ByteOrder.LITTLE_ENDIAN);
			for (float f : v)
				switch (dtype) {
				case "F32" -> b.putFloat(f);
				case "F16" -> b.putShort(Float.floatToFloat16(f));
				default -> b.putShort((short) (Float.floatToRawIntBits(f) >>> 16));
				}
			long begin = data.size();
			data.writeBytes(b.array());
			head.append(",\"").append(e.getKey()).append("\":{\"dtype\":\"").append(dtype).append("\",\"shape\":")
					.append(java.util.Arrays.toString(shape).replace(" ", "")).append(",\"data_offsets\":[").append(begin)
					.append(',').append(data.size()).append("]}");
		}
		byte[] h = head.append('}').toString().getBytes(StandardCharsets.UTF_8);
		ByteArrayOutputStream out = new ByteArrayOutputStream();
		out.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(h.length).array());
		out.writeBytes(h);
		out.writeBytes(data.toByteArray());
		Files.write(file, out.toByteArray());
		return file;
	}

	@Test
	@DisplayName("SafeTensorsFile reads F32, F16 and BF16 tensors by name and refuses a missing one by name")
	void readsDtypes() throws IOException {
		Map<String, Object[]> t = new LinkedHashMap<>();
		t.put("a", new Object[] { "F32", new long[] { 2 }, new float[] { 1.5f, -2f } });
		t.put("b", new Object[] { "F16", new long[] { 1, 2 }, new float[] { 0.25f, 3f } });
		t.put("c", new Object[] { "BF16", new long[] { 2 }, new float[] { -0.5f, 8f } });
		SafeTensorsFile f = SafeTensorsFile.open(safetensors(dir.resolve("m.safetensors"), t));
		assertThat(f.floats("a")).containsExactly(1.5f, -2f);
		assertThat(f.floats("b")).containsExactly(0.25f, 3f);
		assertThat(f.floats("c")).containsExactly(-0.5f, 8f);
		assertThat(f.entry("b").shape()).containsExactly(1, 2);
		assertThatThrownBy(() -> f.floats("d")).isInstanceOf(IOException.class).hasMessageContaining("no tensor d");
	}

	@Test
	@DisplayName("a file that is not safetensors is refused naming the file")
	void refusesGarbage() throws IOException {
		Path p = Files.write(dir.resolve("x.safetensors"), new byte[] { 1, 2, 3 });
		assertThatThrownBy(() -> SafeTensorsFile.open(p)).isInstanceOf(IOException.class);
		Path q = Files.write(dir.resolve("y.safetensors"),
				ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN).putLong(4).put("{x:1".getBytes()).array());
		assertThatThrownBy(() -> SafeTensorsFile.open(q)).isInstanceOf(IOException.class).hasMessageContaining("y.safetensors");
	}

	private Path gguf(float[] cls) throws IOException {
		return new SyntheticGguf().meta("general.architecture", "jina-bert-v2")
				.tensor("cls.weight", SyntheticGguf.F32, cls, 2).tensor("cls.bias", SyntheticGguf.F32, new float[] { 0.5f }, 1)
				.write(dir.resolve("model.gguf"));
	}

	private void companion(float[] classifier) throws IOException {
		Map<String, Object[]> t = new LinkedHashMap<>();
		t.put("bert.pooler.dense.weight", new Object[] { "BF16", new long[] { 2, 2 }, new float[] { 1, 0, 0, 2 } });
		t.put("bert.pooler.dense.bias", new Object[] { "BF16", new long[] { 2 }, new float[] { 0, 1 } });
		t.put("classifier.weight", new Object[] { "BF16", new long[] { 1, 2 }, classifier });
		safetensors(dir.resolve("model.safetensors"), t);
	}

	@Test
	@DisplayName("the score is the file's classifier on tanh(pooler(x[0])), the pooler read from <file>.safetensors")
	void scoresWithCompanionPooler() throws IOException {
		Path g = gguf(new float[] { 1f, -1f });
		companion(new float[] { 1f, -1f });
		try (GgufReader r = GgufReader.open(g)) {
			PooledRerankHead head = new PooledRerankHead(r, g, 2, "cls");
			float[] s = head.scores(new float[][] { { 0.5f, 0.25f } });
			// p = tanh([0.5, 2 * 0.25 + 1]) ; score = p0 - p1 + 0.5
			assertThat(s[0]).isCloseTo((float) (Math.tanh(0.5) - Math.tanh(1.5) + 0.5), within(1e-6f));
		}
	}

	@Test
	@DisplayName("no companion: refused naming the expected path; another model's companion: refused")
	void refusesMissingOrForeignCompanion() throws IOException {
		Path g = gguf(new float[] { 1f, -1f });
		try (GgufReader r = GgufReader.open(g)) {
			assertThatThrownBy(() -> new PooledRerankHead(r, g, 2, "cls")).isInstanceOf(UnsupportedModelException.class)
					.hasMessageContaining("model.safetensors").hasMessageContaining("bert.pooler.dense");
			companion(new float[] { 1f, 1f });
			assertThatThrownBy(() -> new PooledRerankHead(r, g, 2, "cls")).isInstanceOf(UnsupportedModelException.class)
					.hasMessageContaining("another model");
		}
	}

	@Test
	@DisplayName("ALiBi slopes follow the published code: 12 heads = 8 of 2^-k, then 4 odd ones of 16 halved")
	void jinaSlopes() {
		double[] s = EncoderAlibiAttention.slopes(12);
		for (int i = 0; i < 8; i++)
			assertThat(s[i]).isCloseTo(Math.pow(2, -(i + 1)), within(1e-15));
		double[] extra = { Math.pow(2, -1.5), Math.pow(2, -2.5), Math.pow(2, -3.5), Math.pow(2, -4.5) };
		for (int i = 0; i < 4; i++)
			assertThat(s[8 + i]).isCloseTo(extra[i], within(1e-15));
		assertThat(EncoderAlibiAttention.slopes(8)).hasSize(8);
	}
}
