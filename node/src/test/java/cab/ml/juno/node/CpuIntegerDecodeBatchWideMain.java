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

/**
 * The child JVM of {@link CpuIntegerDecodeBatchTest}'s 256-bit rows: each decode batch at 256 bits against the 256-bit
 * single-row kernel, bit for bit. Prints {@code 256-bit rows identical: <n>} and exits 0, or prints the first
 * difference and exits 1.
 */
public final class CpuIntegerDecodeBatchWideMain {

	/** {type, rows, cols, batch}. */
	static final int[][] ROWS = { { 12, 37, 1024, 2 }, { 12, 33, 512, 5 }, { 12, 20, 2048, 8 }, { 13, 37, 1024, 2 },
			{ 13, 33, 512, 7 }, { 14, 37, 1024, 2 }, { 14, 33, 512, 7 }, { 8, 33, 96, 3 } };

	private CpuIntegerDecodeBatchWideMain() {
	}

	public static void main(String[] args) {
		for (int[] r : ROWS) {
			String mismatch = CpuIntegerDecodeBatchTest.firstMismatch(r[0], r[1], r[2], r[3], true);
			if (mismatch != null) {
				System.out.println(mismatch);
				System.exit(1);
			}
		}
		System.out.println("256-bit rows identical: " + ROWS.length);
		System.exit(0);
	}
}
