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

import java.io.IOException;

/**
 * An encoder weight decoded to float once at load: {@code rows} outputs by {@code cols} inputs, row-major (GGUF dims
 * {@code [cols, rows]}, innermost first). Four bytes per value: an encoder's matmuls are compute-bound, and the float
 * product ({@link EncoderGemm}) is both exact and faster there than the 8-bit integer path; the cost is memory
 * (bge-reranker-base about 340 MB, bge-reranker-v2-m3 about 1.2 GB besides its token table).
 *
 * @param data {@code [rows * cols]}
 */
record EncoderWeight(float[] data, int rows, int cols) {

	/**
	 * {@code base + ".weight"} with {@code in} inputs and {@code out} outputs.
	 *
	 * @throws UnsupportedModelException when the tensor is missing or has another shape
	 */
	static EncoderWeight load(GgufReader r, String base, int in, int out) throws IOException {
		EncoderConfig.requireTensor(r, base + ".weight", in, out);
		return new EncoderWeight(r.tensor(base + ".weight"), out, in);
	}
}
