package cab.ml.juno.node;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * For live tests on real files (juno-master's {@code ModelLiveRunnerIT}): every tensor of a GGUF file opens with
 * {@link GgufReader#tensorRaw} and its first row decodes, all values finite, through the decoder of the GPU upload
 * ({@link LlamaTransformerHandler#dequantize}), the one decode path that takes every supported tensor type. The file is
 * mapped and only the first row of each tensor read, so it is quick on any file size; it runs whatever the file's
 * architecture.
 */
public final class GgufTensorDecodeCheck {

	/** Tensors checked, how many of each GGUF tensor type, and one line per tensor that failed. */
	public record Result(int tensors, Map<Integer, Integer> typeCounts, List<String> failures) {
	}

	private GgufTensorDecodeCheck() {
	}

	public static Result run(Path model) throws IOException {
		Map<Integer, Integer> types = new TreeMap<>();
		List<String> failures = new ArrayList<>();
		List<String> names;
		try (GgufReader r = GgufReader.open(model, true)) { // mapped: only the first rows are read
			names = r.tensorNames();
			for (String name : names) {
				int type = r.tensorType(name);
				types.merge(type, 1, Integer::sum);
				try {
					int cols = Math.toIntExact(r.tensorDims(name)[0]);
					GgufReader.QuantizedTensor all = r.tensorRaw(name);
					GgufReader.QuantizedTensor row = new GgufReader.QuantizedTensor(name, type, cols,
							all.data().asSlice(0, GgufReader.rawByteCount(type, cols)));
					float[] y = LlamaTransformerHandler.dequantize(row, 1, cols);
					int nonFinite = 0;
					for (float v : y)
						if (!Float.isFinite(v))
							nonFinite++;
					if (y.length != cols || nonFinite > 0)
						failures.add(name + " (type " + type + "): " + y.length + " of " + cols + " values, " + nonFinite
								+ " not finite");
				} catch (RuntimeException e) {
					failures.add(name + " (type " + type + "): " + e);
				}
			}
		}
		return new Result(names.size(), types, failures);
	}
}
