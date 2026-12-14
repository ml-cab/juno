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
package cab.ml.juno.player;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

import cab.ml.juno.node.GgufQuantTarget;
import cab.ml.juno.node.GgufQuantizer;

/**
 * Entry point for {@code juno quantize}: writes a copy of an F32, F16 or BF16 GGUF (or llamafile) with its weights in
 * one of the formats of {@link GgufQuantTarget}, every one of which Juno reads back. What happens to each tensor:
 * {@link GgufQuantizer}.
 *
 * <pre>
 *   juno quantize --model-path model-f16.gguf --type Q4_K [--output model-Q4_K.gguf]
 * </pre>
 *
 * A refusal (unknown or unwritable type, unsupported architecture, a quantized source, an output that is the model) is
 * one {@code ERROR:} line and exit status 1.
 */
public final class QuantizeMain {

	private QuantizeMain() {
	}

	public static void main(String[] args) {
		AnsiSupport.enable();
		silenceLibraryLogging();
		String model = System.getenv("MODEL_PATH");
		String type = null;
		String output = null;
		for (int i = 0; i < args.length; i++) {
			switch (args[i]) {
			case "--model-path" -> model = value(args, ++i);
			case "--type" -> type = value(args, ++i);
			case "--output" -> output = value(args, ++i);
			case "--help", "-h" -> {
				printHelp();
				return;
			}
			default -> fail("unknown quantize flag " + args[i] + "; run: juno quantize --help");
			}
		}
		if (model == null)
			fail("--model-path is required; run: juno quantize --help");
		if (type == null)
			fail("--type is required (one of " + GgufQuantTarget.names() + ")");
		GgufQuantTarget target;
		try {
			target = GgufQuantTarget.parse(type);
		} catch (IllegalArgumentException e) {
			fail(e.getMessage());
			return;
		}
		Path source = Path.of(model);
		if (!Files.isRegularFile(source))
			fail("model not found: " + model);
		Path out = Path.of(output != null ? output : defaultOutput(model, target));

		System.out.println("Quantizing " + source.toAbsolutePath() + " to " + target);
		System.out.println("  output : " + out.toAbsolutePath());
		long t0 = System.nanoTime();
		GgufQuantizer.Result result;
		try {
			int[] lastTenth = { 0 };
			result = GgufQuantizer.quantize(source, target, out, (index, total, tensor) -> {
				if (tensor.note() != null)
					System.out.println("  " + tensor.name() + ": " + tensor.note());
				int tenth = (index + 1) * 10 / total;
				if (tenth > lastTenth[0]) {
					lastTenth[0] = tenth;
					System.out.println("  " + (index + 1) + " of " + total + " tensors written");
				}
			});
		} catch (java.nio.file.NoSuchFileException e) {
			fail("no such file or directory: " + e.getMessage());
			return;
		} catch (IllegalArgumentException | IOException e) {
			fail(e.getMessage());
			return;
		}
		double seconds = (System.nanoTime() - t0) / 1e9;
		Map<String, Integer> types = new TreeMap<>();
		for (GgufQuantizer.TensorPlan t : result.tensors())
			types.merge(GgufQuantizer.typeName(t.outputType()), 1, Integer::sum);
		System.out.println(String.format(Locale.ROOT, "Done in %.1f s: %d tensors (%s); %.2f GB -> %.2f GB", seconds,
				result.tensors().size(), types.toString().replaceAll("[{}]", "").replace('=', ' '),
				result.sourceBytes() / 1e9, result.outputBytes() / 1e9));
		System.out.println("Load it with:  juno local --model-path " + out);
	}

	/** {@code <model without .gguf/.llamafile>-<TYPE>.gguf} beside the model. */
	static String defaultOutput(String model, GgufQuantTarget target) {
		String base = model;
		for (String ext : new String[] { ".gguf", ".llamafile" })
			if (base.toLowerCase(Locale.ROOT).endsWith(ext)) {
				base = base.substring(0, base.length() - ext.length());
				break;
			}
		return base + "-" + target.name() + ".gguf";
	}

	private static String value(String[] args, int i) {
		if (i >= args.length)
			fail(args[i - 1] + " needs a value; run: juno quantize --help");
		return args[i];
	}

	private static void silenceLibraryLogging() {
		java.util.logging.LogManager.getLogManager().reset();
		java.util.logging.Logger.getLogger("").setLevel(java.util.logging.Level.OFF);
	}

	private static void printHelp() {
		System.out.println();
		System.out.println("  juno quantize -- write a quantized copy of an F32, F16 or BF16 GGUF");
		System.out.println();
		System.out.println("  Usage:");
		System.out.println("    juno quantize --model-path model-f16.gguf --type Q4_K [--output model-Q4_K.gguf]");
		System.out.println();
		System.out.println("  Options:");
		System.out.println("    --model-path PATH    Source GGUF or llamafile with F32, F16 or BF16 weights (required)");
		System.out.println("    --type TYPE          Target format (required): " + GgufQuantTarget.names());
		System.out.println("    --output PATH        Output GGUF (default: <model>-<TYPE>.gguf); never the model file");
		System.out.println("    --heap SIZE          JVM heap (default: 4g)");
		System.out.println("    --help               Show this message");
		System.out.println();
		System.out.println("  Every tensor of two or more dimensions is encoded to TYPE, except:");
		System.out.println("    - the output projection gets Q6_K when TYPE has fewer bits per weight;");
		System.out.println("    - Q2_K writes the attention value and output and the feed-forward matrices");
		System.out.println("      in Q3_K, as published Q2_K files do (a small model is unusable otherwise);");
		System.out.println("    - a row length that is not a multiple of 256 takes a 32-weight format");
		System.out.println("      (Q2_K, Q3_K -> Q4_0; Q4_K -> Q5_0; Q5_K -> Q5_1; Q6_K -> Q8_0), and one");
		System.out.println("      that is not a multiple of 32 keeps its type;");
		System.out.println("    - one-dimensional tensors and expert routers keep their type.");
		System.out.println("  IQ formats are read but not written (they need importance data). A source");
		System.out.println("  whose weights are already quantized is refused.");
		System.out.println();
		System.out.println("  Example:");
		System.out.println("    juno quantize --model-path models/tinyllama-f16.gguf --type Q4_K");
		System.out.println("    juno local --model-path models/tinyllama-f16-Q4_K.gguf");
		System.out.println();
	}

	private static void fail(String message) {
		System.err.println("ERROR: " + message);
		System.exit(1);
	}
}
