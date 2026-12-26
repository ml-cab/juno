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

import java.util.ArrayList;
import java.util.List;

/**
 * What a shard's weight matrices take on the device, worked out from the model file's header before the first of them is
 * uploaded: packed in their file format where a kernel multiplies it ({@link Q4KResidentUpload#preferPacked}), otherwise
 * expanded to FP16, or FP32 on a backend without FP16 kernels. {@link UploadStopRule} budgets the upload with these
 * sizes and {@link ExpandedWeightsNotice} says which formats are expanded.
 *
 * <p>Sizes are what the driver hands out: an allocation over 1 MiB takes whole pages of {@link #PAGE_BYTES}, smaller ones
 * share pages. On a GTX 1080 that matches the memory an upload holds within 0.5% on 18 model files, where the sum of the
 * matrix sizes falls up to a quarter short.
 */
final class WeightUploadPlan {

	/** The driver's page for an allocation of more than half of it. */
	static final long PAGE_BYTES = 2L << 20;

	/** The projections every handler uploads as they are in the file; {@code ffn_up} and {@code attn_qkv} may be fused. */
	private static final String[] PROJECTIONS = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down" };

	/** {@link Matrix#layer()} of the output projection. */
	static final int OUTPUT = -1;

	/**
	 * One weight matrix as it is uploaded.
	 *
	 * @param layer       layer within the shard, or {@link #OUTPUT}
	 * @param type        GGUF tensor type in the file
	 * @param packed      kept in that format on the device
	 * @param fileBytes   size in the file
	 * @param deviceBytes size on the device, before pages
	 */
	record Matrix(int layer, int type, int rows, int cols, boolean packed, long fileBytes, long deviceBytes) {
	}

	private final List<Matrix> matrices;

	private WeightUploadPlan(List<Matrix> matrices) {
		this.matrices = List.copyOf(matrices);
	}

	/**
	 * The plan of layers {@code [startLayer, endLayer)} of the LLaMA family, Phi-3 or Qwen3.
	 *
	 * @param output        whether the shard has the output projection ({@code token_embd.weight} when tied)
	 * @param packed        whether formats with a packed kernel stay packed
	 * @param expandedBytes bytes a weight takes in every other matrix: 2 for FP16, 4 for FP32
	 */
	static WeightUploadPlan of(GgufReader r, int startLayer, int endLayer, boolean output, boolean packed,
			int expandedBytes) {
		List<Matrix> m = new ArrayList<>();
		for (int i = startLayer; i < endLayer; i++) {
			String blk = "blk." + i + ".";
			int layer = i - startLayer;
			for (String name : PROJECTIONS)
				add(m, r, blk + name + ".weight", layer, packed, expandedBytes, 1);
			// Phi-3 fuses gate and up in ffn_up, and Q, K and V in attn_qkv.
			add(m, r, blk + "ffn_up.weight", layer, packed, expandedBytes, r.hasTensor(blk + "attn_qkv.weight") ? 2 : 1);
			add(m, r, blk + "attn_qkv.weight", layer, packed, expandedBytes, 3);
		}
		if (output)
			add(m, r, r.hasTensor("output.weight") ? "output.weight" : "token_embd.weight", OUTPUT, packed, expandedBytes, 1);
		return new WeightUploadPlan(m);
	}

	/** One tensor, if the file has it: one matrix when packed, one per fused part when expanded. */
	private static void add(List<Matrix> m, GgufReader r, String name, int layer, boolean packed, int expandedBytes,
			int parts) {
		if (!r.hasTensor(name))
			return;
		int type = r.tensorType(name);
		long[] dims = r.tensorDims(name);
		int cols = (int) dims[0], rows = (int) dims[1];
		if (packed && MmqLayout.supports(type, cols)) {
			m.add(new Matrix(layer, type, rows, cols, true, GgufReader.rawByteCount(type, dims[0] * dims[1]),
					MmqLayout.require(type).deviceBytes(rows, cols)));
			return;
		}
		// Q is as wide as the model, K and V share the rest; gate and up are halves.
		int[] split = switch (parts) {
		case 3 -> new int[] { cols, (rows - cols) / 2, (rows - cols) / 2 };
		case 2 -> new int[] { rows / 2, rows / 2 };
		default -> new int[] { rows };
		};
		for (int part : split)
			m.add(new Matrix(layer, type, part, cols, false, GgufReader.rawByteCount(type, (long) part * cols),
					(long) part * cols * expandedBytes));
	}

	List<Matrix> matrices() {
		return matrices;
	}

	/** Device bytes of one layer of the shard. */
	long layerBytes(int layer) {
		long bytes = 0;
		for (Matrix m : matrices)
			if (m.layer() == layer)
				bytes += pageBytes(m.deviceBytes());
		return bytes;
	}

	/** Device bytes of the output projection, 0 when the shard has none. */
	long outputBytes() {
		return layerBytes(OUTPUT);
	}

	/** Device memory an allocation of {@code bytes} takes. */
	static long pageBytes(long bytes) {
		return bytes <= PAGE_BYTES / 2 ? bytes : (bytes + PAGE_BYTES - 1) / PAGE_BYTES * PAGE_BYTES;
	}
}
