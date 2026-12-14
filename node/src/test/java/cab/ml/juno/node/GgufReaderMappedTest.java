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

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Mapped weight loading reads the same bytes as reading the tensor into a heap array, for every packed type Juno
 * loads, and the mapped weights outlive the reader that mapped them (handlers close their reader after loading).
 */
class GgufReaderMappedTest {

	/** GGML type id, elements per block, bytes per block. */
	private static final int[][] TYPES = { { 0, 1, 4 }, { 1, 1, 2 }, { 2, 32, 18 }, { 8, 32, 34 },
			{ 10, 256, 84 }, { 11, 256, 110 }, { 12, 256, 144 }, { 13, 256, 176 }, { 14, 256, 210 } };

	private static Path model(Path dir, byte[][] data) throws IOException {
		Phi3TransformerHandlerTest.GgufAssembler gguf = new Phi3TransformerHandlerTest.GgufAssembler();
		gguf.addString("general.architecture", "llama");
		for (int i = 0; i < TYPES.length; i++) {
			int[] t = TYPES[i];
			long nelems = 2L * 256;
			gguf.addTensor("t" + t[0], t[0], new long[] { 256, 2 }, data[i]);
			assertThat(GgufReader.rawByteCount(t[0], nelems)).isEqualTo(data[i].length);
		}
		Path file = dir.resolve("types.gguf");
		Files.write(file, gguf.build());
		return file;
	}

	private static byte[][] randomData() {
		Random rnd = new Random(84);
		byte[][] data = new byte[TYPES.length][];
		for (int i = 0; i < TYPES.length; i++) {
			int[] t = TYPES[i];
			data[i] = new byte[(int) (2L * 256 / t[1] * t[2])];
			rnd.nextBytes(data[i]);
		}
		return data;
	}

	@Test
	void mapped_and_copied_tensors_hold_the_file_bytes(@TempDir Path dir) throws IOException {
		byte[][] data = randomData();
		Path file = model(dir, data);
		try (GgufReader mapped = GgufReader.open(file, true); GgufReader copied = GgufReader.open(file, false)) {
			for (int i = 0; i < TYPES.length; i++) {
				String name = "t" + TYPES[i][0];
				GgufReader.QuantizedTensor m = mapped.tensorRaw(name);
				GgufReader.QuantizedTensor c = copied.tensorRaw(name);
				assertThat(m.data().isNative()).as(name + " mapped").isTrue();
				assertThat(c.data().isNative()).as(name + " copied (native, so the kernels see one segment kind)").isTrue();
				assertThat(m.data().toArray(ValueLayout.JAVA_BYTE)).as(name).isEqualTo(data[i]);
				assertThat(c.data().toArray(ValueLayout.JAVA_BYTE)).as(name).isEqualTo(data[i]);
				assertThat(m.type()).isEqualTo(c.type());
				assertThat(m.nelems()).isEqualTo(c.nelems());
			}
		}
	}

	@Test
	void mapped_weights_stay_readable_after_the_reader_is_closed(@TempDir Path dir) throws IOException {
		byte[][] data = randomData();
		Path file = model(dir, data);
		GgufReader.QuantizedTensor q;
		try (GgufReader r = GgufReader.open(file, true)) {
			q = r.tensorRaw("t12");
		}
		System.gc();
		assertThat(q.data().toArray(ValueLayout.JAVA_BYTE)).isEqualTo(data[6]);
	}

	@Test
	void mapped_weights_are_read_only(@TempDir Path dir) throws IOException {
		Path file = model(dir, randomData());
		try (GgufReader r = GgufReader.open(file, true)) {
			MemorySegment w = r.tensorRaw("t8").data();
			assertThat(w.isReadOnly()).isTrue();
			assertThatThrownBy(() -> w.set(ValueLayout.JAVA_BYTE, 0, (byte) 1))
					.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("read-only");
		}
	}

	@Test
	void mapping_honours_a_gguf_that_starts_inside_a_container(@TempDir Path dir) throws IOException {
		byte[][] data = randomData();
		byte[] gguf = Files.readAllBytes(model(dir, data));
		byte[] prefix = new byte[4099]; // not page aligned: the mapping must not assume it
		new Random(1).nextBytes(prefix);
		byte[] container = new byte[prefix.length + gguf.length];
		System.arraycopy(prefix, 0, container, 0, prefix.length);
		System.arraycopy(gguf, 0, container, prefix.length, gguf.length);
		Path file = dir.resolve("container.bin");
		Files.write(file, container);
		try (GgufReader r = GgufReader.openAtDataOffset(file, prefix.length, true)) {
			for (int i = 0; i < TYPES.length; i++)
				assertThat(r.tensorRaw("t" + TYPES[i][0]).data().toArray(ValueLayout.JAVA_BYTE)).isEqualTo(data[i]);
		}
	}

	@Test
	void heap_tensor_bytes_are_the_array_it_was_built_on() {
		byte[] raw = new byte[34];
		GgufReader.QuantizedTensor q = new GgufReader.QuantizedTensor("w", 8, 32, raw);
		assertThat(q.bytes()).isSameAs(raw);
		assertThat(q.data().byteSize()).isEqualTo(34);
	}

	@Test
	void mapping_mode_parses_the_flag_values_and_refuses_others() {
		assertThat(WeightMapping.parse(null)).isEqualTo(WeightMapping.Mode.AUTO);
		assertThat(WeightMapping.parse(" ON ")).isEqualTo(WeightMapping.Mode.ON);
		assertThat(WeightMapping.parse("off")).isEqualTo(WeightMapping.Mode.OFF);
		assertThat(WeightMapping.maps(WeightMapping.Mode.ON)).isTrue();
		assertThat(WeightMapping.maps(WeightMapping.Mode.AUTO)).isTrue();
		assertThat(WeightMapping.maps(WeightMapping.Mode.OFF)).isFalse();
		assertThatThrownBy(() -> WeightMapping.parse("yes")).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("--mmap-weights yes").hasMessageContaining("auto, on or off");
	}
}
