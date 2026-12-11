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

import java.util.Arrays;

import org.junit.jupiter.api.Test;

/** The device layouts the packed-weight kernels read: where the pad bytes go, and which matrices qualify. */
class MmqLayoutTest {

	private static byte[] counting(int n) {
		byte[] b = new byte[n];
		for (int i = 0; i < n; i++)
			b[i] = (byte) (i + 1);
		return b;
	}

	@Test
	void thirtyTwoWeightBlocksGetTwoPadBytesAfterTheirScale() {
		byte[] q80 = counting(2 * 34);
		byte[] dev = MmqLayout.Q8_0.toDevice(q80);
		assertThat(dev).hasSize(2 * 36);
		for (int b = 0; b < 2; b++) {
			assertThat(Arrays.copyOfRange(dev, 36 * b, 36 * b + 2)).containsExactly(Arrays.copyOfRange(q80, 34 * b, 34 * b + 2));
			assertThat(Arrays.copyOfRange(dev, 36 * b + 2, 36 * b + 4)).containsExactly(0, 0);
			assertThat(Arrays.copyOfRange(dev, 36 * b + 4, 36 * b + 36))
					.containsExactly(Arrays.copyOfRange(q80, 34 * b + 2, 34 * b + 34));
		}
		byte[] q40 = counting(18);
		assertThat(MmqLayout.Q4_0.toDevice(q40)).containsExactly(concat(Arrays.copyOfRange(q40, 0, 2), new byte[2],
				Arrays.copyOfRange(q40, 2, 18)));
	}

	@Test
	void iq4NlBlocksTakeQ4_0sDeviceLayout() {
		byte[] iq = counting(2 * 18);
		assertThat(MmqLayout.forType(20)).isSameAs(MmqLayout.IQ4_NL);
		assertThat(MmqLayout.IQ4_NL.toDevice(iq)).containsExactly(MmqLayout.Q4_0.toDevice(iq));
		assertThat(MmqLayout.IQ4_NL.deviceBytes(4, 256)).isEqualTo(4 * 8 * 20);
		assertThat(MmqLayout.supports(20, 2048)).isTrue();
		assertThat(MmqLayout.supports(20, 96)).as("IQ4_NL, 96 columns: three blocks, no super-block").isFalse();
		assertThat(MmqLayout.supports(23, 2048)).as("IQ4_XS has no packed kernel").isFalse();
	}

	@Test
	void q3kAndQ6kArePaddedAtTheEndAndTheOthersKeptAsTheyAre() {
		byte[] q3 = counting(110);
		assertThat(MmqLayout.Q3_K.toDevice(q3)).containsExactly(concat(q3, new byte[2]));
		byte[] q6 = counting(210);
		assertThat(MmqLayout.Q6_K.toDevice(q6)).containsExactly(concat(q6, new byte[14]));
		assertThat(DeviceQ4KMatrix.padQ6KBlocks(q6)).containsExactly(MmqLayout.Q6_K.toDevice(q6));
		byte[] q2 = counting(84);
		assertThat(MmqLayout.Q2_K.toDevice(q2)).isSameAs(q2);
		byte[] q4 = counting(144);
		assertThat(MmqLayout.Q4_K.toDevice(q4)).isSameAs(q4);
	}

	@Test
	void aMatrixQualifiesOnlyWithWholeSuperBlocksPerRow() {
		assertThat(MmqLayout.supports(8, 512)).isTrue();
		assertThat(MmqLayout.supports(2, 2048)).isTrue();
		assertThat(MmqLayout.supports(8, 96)).as("Q8_0, 96 columns: three blocks, no super-block").isFalse();
		assertThat(MmqLayout.supports(3, 512)).as("Q4_1 has no packed kernel").isFalse();
		assertThat(MmqLayout.Q8_0.fileBytes(4, 256)).isEqualTo(4 * 8 * 34);
		assertThat(MmqLayout.Q8_0.deviceBytes(4, 256)).isEqualTo(4 * 8 * 36);
		assertThatThrownBy(() -> MmqLayout.Q4_0.validateMatrix(4, 96)).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("Q4_0").hasMessageContaining("256");
		assertThatThrownBy(() -> MmqLayout.require(7)).hasMessageContaining("type 7");
	}

	private static byte[] concat(byte[]... parts) {
		int n = 0;
		for (byte[] p : parts)
			n += p.length;
		byte[] out = new byte[n];
		int o = 0;
		for (byte[] p : parts) {
			System.arraycopy(p, 0, out, o, p.length);
			o += p.length;
		}
		return out;
	}
}
