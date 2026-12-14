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

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Random;

import org.junit.jupiter.api.Test;

/** The packed scale reads give every scale exactly as the per-byte readers do. */
class WeightBytesTest {

	@Test
	void packedQ4kScalesAndMinsEqualThePerByteReaders() {
		Random rnd = new Random(7);
		byte[] header = new byte[16]; // d, dmin, 12 scale bytes
		for (int trial = 0; trial < 20_000; trial++) {
			if (trial == 0)
				Arrays.fill(header, (byte) 0xFF);
			else
				rnd.nextBytes(header);
			MemorySegment seg = MemorySegment.ofArray(header);
			long h0 = seg.get(WeightBytes.LE64, 0);
			long h1 = seg.get(WeightBytes.LE64, 8);
			long scales = WeightBytes.q4kScales(h0, h1);
			long mins = WeightBytes.q4kMins(h0, h1);
			for (int j = 0; j < 8; j++) {
				assertThat((float) WeightBytes.ubyte(scales, j)).isEqualTo(LlamaTransformerHandler.q4kScaleRaw(header, 4, j));
				assertThat((float) WeightBytes.ubyte(mins, j)).isEqualTo(LlamaTransformerHandler.q4kMinRaw(header, 4, j));
			}
		}
	}

	@Test
	void signedBytesOfOneLoadAreTheStoredQ6kScales() {
		byte[] scales = { -128, -1, 0, 1, 127, -32, 31, 64 };
		long packed = MemorySegment.ofArray(scales).get(WeightBytes.LE64, 0);
		for (int j = 0; j < 8; j++)
			assertThat(WeightBytes.sbyte(packed, j)).isEqualTo(scales[j]);
	}
}
