package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * {@link GgufQuantizer} on a small synthetic llama file: for every target, the output opens with {@link GgufReader},
 * keeps tensor order, dimensions and metadata, gives each tensor the type the rules say (Q2_K's feed-forward
 * matrices at Q3_K), and decodes within the format's bound per block; and the refusals.
 *
 * <p>The bound per block is a root-mean-square error of at most 1.5 times that of rounding to the nearest level,
 * {@code step / sqrt(12)}, where {@code step} is the level spacing of the format over the block's largest magnitude:
 * {@code 1 / 2^(b-1)} for a symmetric b-bit format, {@code 2 / (2^b - 1)} for one with a minimum. An all-zero block
 * decodes to zeros.
 */
class GgufQuantizerTest {

	@TempDir
	Path dir;

	private static final int ROWS = 8;

	@ParameterizedTest
	@EnumSource(GgufQuantTarget.class)
	void every_target_writes_a_file_juno_reads_back_within_the_format_bound(GgufQuantTarget target) throws IOException {
		Path source = source(dir.resolve("model.gguf"));
		Path output = dir.resolve("model-" + target + ".gguf");

		List<String> progress = new ArrayList<>();
		GgufQuantizer.Result result = GgufQuantizer.quantize(source, target, output,
				(i, total, t) -> progress.add(i + "/" + total + " " + t.name()));

		GgufQuantTarget embd = target.bitsPerWeight < GgufQuantTarget.Q6_K.bitsPerWeight ? GgufQuantTarget.Q6_K : target;
		GgufQuantTarget ffn = target == GgufQuantTarget.Q2_K ? GgufQuantTarget.Q3_K : target;
		GgufQuantTarget shortRow = ffn.block == 256 ? ffn.fallback() : ffn;
		try (GgufReader src = GgufReader.open(source, false); GgufReader out = GgufReader.open(output, false)) {
			assertThat(out.tensorOrder()).isEqualTo(src.tensorOrder());
			for (String name : src.tensorOrder())
				assertThat(out.tensorDims(name)).as(name).isEqualTo(src.tensorDims(name));
			assertThat(out.tensorType("token_embd.weight")).as("tied output projection").isEqualTo(embd.type);
			assertThat(out.tensorType("blk.0.attn_norm.weight")).isEqualTo(SyntheticGguf.F32);
			assertThat(out.tensorType("blk.0.attn_q.weight")).isEqualTo(target.type);
			assertThat(out.tensorType("blk.0.ffn_down.weight")).as("feed-forward").isEqualTo(ffn.type);
			assertThat(out.tensorType("blk.0.ffn_up.weight")).as("row of 96").isEqualTo(shortRow.type);
			assertThat(out.tensorType("blk.0.odd.weight")).as("row of 40").isEqualTo(SyntheticGguf.F16);
			assertThat(out.tensorType("blk.0.ffn_gate_inp.weight")).as("router").isEqualTo(SyntheticGguf.F32);

			assertThat(out.metaString("general.architecture")).isEqualTo("llama");
			assertThat(out.meta("tokenizer.ggml.tokens")).isEqualTo(new Object[] { "<s>", "</s>", "hello" });
			assertThat(out.metaFloat("llama.attention.layer_norm_rms_epsilon", 0f)).isEqualTo(1e-5f);
			assertThat(out.metaInt("general.file_type", -1)).isEqualTo(target.fileType);
			assertThat(out.metaInt("general.quantization_version", -1)).isEqualTo(2);
			assertThat(out.allMetadata()).hasSize(src.allMetadata().size() + 1);

			double worst = 0;
			for (String name : out.tensorOrder()) {
				assertThat(out.tensorAbsoluteOffset(name) % 32).as("alignment of " + name).isZero();
				worst = Math.max(worst, assertWithinBound(name, out.tensorType(name), (int) src.tensorDims(name)[0],
						src.tensor(name), out.tensor(name)));
			}
			System.out.printf("%s: worst block at %.2f of its bound%n", target, worst);
		}
		assertThat(progress).hasSize(result.tensors().size()).first().isEqualTo("0/7 token_embd.weight");
		assertThat(result.outputBytes()).isEqualTo(Files.size(output));
		assertThat(dir.resolve(output.getFileName() + ".part")).doesNotExist();
	}

	@Test
	void an_output_that_is_the_model_however_spelled_is_refused_and_the_model_is_untouched() throws IOException {
		Path source = source(dir.resolve("model.gguf"));
		byte[] before = Files.readAllBytes(source);

		assertThatThrownBy(() -> GgufQuantizer.quantize(source, GgufQuantTarget.Q8_0,
				dir.resolve(".").resolve("model.gguf"), null))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("is the same file as the model");

		assertThat(Files.readAllBytes(source)).isEqualTo(before);
		assertThat(dir.resolve("model.gguf.part")).doesNotExist();
	}

	@Test
	void a_weight_that_is_already_quantized_is_refused_and_no_output_is_left() throws IOException {
		Path source = new SyntheticGguf().meta("general.architecture", "llama")
				.tensor("token_embd.weight", SyntheticGguf.F16, new float[256 * 2], 256, 2)
				.raw("blk.0.attn_q.weight", GgufQuantTarget.Q8_0.type, new byte[8 * 34], 256, 1)
				.write(dir.resolve("q8.gguf"));
		Path output = dir.resolve("q8-Q4_K.gguf");

		assertThatThrownBy(() -> GgufQuantizer.quantize(source, GgufQuantTarget.Q4_K, output, null))
				.isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("blk.0.attn_q.weight is Q8_0")
				.hasMessageContaining("start from an unquantized file");
		assertThat(output).doesNotExist();
		assertThat(dir.resolve("q8-Q4_K.gguf.part")).doesNotExist();
	}

	@Test
	void an_architecture_no_handler_reads_is_refused() throws IOException {
		Path source = new SyntheticGguf().meta("general.architecture", "made-up-arch")
				.tensor("blk.0.attn_q.weight", SyntheticGguf.F32, new float[256], 256, 1)
				.write(dir.resolve("made-up.gguf"));

		assertThatThrownBy(() -> GgufQuantizer.quantize(source, GgufQuantTarget.Q8_0, dir.resolve("out.gguf"), null))
				.isInstanceOf(UnsupportedModelException.class).hasMessageContaining("made-up-arch");
		assertThat(dir.resolve("out.gguf")).doesNotExist();
	}

	@Test
	void only_formats_juno_reads_back_can_be_chosen() {
		assertThat(GgufQuantTarget.parse("q4_k")).isEqualTo(GgufQuantTarget.Q4_K);
		for (String iq : new String[] { "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL",
				"IQ4_XS" })
			assertThatThrownBy(() -> GgufQuantTarget.parse(iq)).isInstanceOf(IllegalArgumentException.class)
					.hasMessageContaining(iq + " is read by Juno but quantize cannot write it")
					.hasMessageContaining("Supported: Q8_0, Q6_K");
		assertThatThrownBy(() -> GgufQuantTarget.parse("F16")).hasMessageContaining("F16 is not a quantized format");
		assertThatThrownBy(() -> GgufQuantTarget.parse("Q8_1")).hasMessageContaining("unknown quantization type 'Q8_1'");
		assertThatThrownBy(() -> GgufQuantTarget.parse("Q4_K_M")).hasMessageContaining("unknown quantization type");
	}

	/**
	 * Seven tensors: a tied embedding (F16), a norm (F32), weights in F16 and BF16 whose rows carry an outlier, an
	 * all-positive row, a zero and a constant block and an all-zero row, a row of 96 (no 256 block fits), a row of 40
	 * (no block fits) and an expert router.
	 */
	private static Path source(Path file) throws IOException {
		Random rnd = new Random(42);
		return new SyntheticGguf().meta("general.architecture", "llama").meta("general.file_type", 1)
				.meta("tokenizer.ggml.tokens", new String[] { "<s>", "</s>", "hello" })
				.meta("llama.attention.layer_norm_rms_epsilon", 1e-5f)
				.meta("llama.rope.dimension_sections", new int[] { 1, 2, 3 })
				.tensor("token_embd.weight", SyntheticGguf.F16, weights(rnd, 6, 256), 256, 6)
				.tensor("blk.0.attn_norm.weight", SyntheticGguf.F32, weights(rnd, 1, 256), 256)
				.tensor("blk.0.attn_q.weight", SyntheticGguf.F16, weights(rnd, ROWS, 256), 256, ROWS)
				.tensor("blk.0.ffn_down.weight", SyntheticGguf.BF16, weights(rnd, ROWS, 512), 512, ROWS)
				.tensor("blk.0.ffn_up.weight", SyntheticGguf.F32, weights(rnd, ROWS, 96), 96, ROWS)
				.tensor("blk.0.odd.weight", SyntheticGguf.F16, weights(rnd, 2, 40), 40, 2)
				.tensor("blk.0.ffn_gate_inp.weight", SyntheticGguf.F32, weights(rnd, 4, 256), 256, 4)
				.write(file);
	}

	/** Gaussian weights of scale 0.02; rows 1 to 4, when present, are the edge cases. */
	private static float[] weights(Random rnd, int rows, int cols) {
		float[] w = new float[rows * cols];
		for (int i = 0; i < w.length; i++)
			w[i] = (float) (rnd.nextGaussian() * 0.02);
		if (rows > 1)
			for (int c = 5; c < cols; c += 37)
				w[cols + c] *= 25;
		if (rows > 2)
			for (int c = 0; c < cols; c++)
				w[2 * cols + c] = Math.abs(w[2 * cols + c]) + 0.01f;
		if (rows > 3)
			for (int c = 0; c < Math.min(cols, 64); c++)
				w[3 * cols + c] = c < 32 ? 0f : 0.015f;
		if (rows > 4)
			for (int c = 0; c < cols; c++)
				w[4 * cols + c] = 0f;
		return w;
	}

	/** Asserts every block of {@code name} within its format's bound; returns the worst block's share of the bound. */
	private static double assertWithinBound(String name, int type, int cols, float[] expected, float[] actual) {
		assertThat(actual).as(name).hasSameSizeAs(expected);
		if (type == SyntheticGguf.F32 || type == SyntheticGguf.F16) {
			assertThat(actual).as(name + " copied").isEqualTo(expected);
			return 0;
		}
		double worst = 0;
		int block = GgufQuantizer.typeName(type).endsWith("_K") ? 256 : 32;
		double bound = rmseBound(type);
		for (int b = 0; b < expected.length; b += block) {
			double amax = 0;
			double sq = 0;
			for (int i = b; i < b + block; i++) {
				amax = Math.max(amax, Math.abs(expected[i]));
				double e = actual[i] - expected[i];
				sq += e * e;
			}
			double rmse = Math.sqrt(sq / block);
			if (amax == 0)
				assertThat(rmse).as("%s block at %d is zero", name, b).isZero();
			else {
				assertThat(rmse / amax).as("%s %s block at %d (row of %d)", name, GgufQuantizer.typeName(type), b, cols)
						.isLessThanOrEqualTo(bound);
				worst = Math.max(worst, rmse / amax / bound);
			}
		}
		return worst;
	}

	/** 1.5 times the error of rounding to the nearest of the format's levels, over the block's largest magnitude. */
	static double rmseBound(int type) {
		double step = switch (GgufQuantizer.typeName(type)) {
		case "Q8_0" -> 1 / 127.0;
		case "Q6_K" -> 1 / 32.0;
		case "Q5_0" -> 1 / 16.0;
		case "Q4_0" -> 1 / 8.0;
		case "Q3_K" -> 1 / 4.0;
		case "Q5_1", "Q5_K" -> 2 / 31.0;
		case "Q4_1", "Q4_K" -> 2 / 15.0;
		case "Q2_K" -> 2 / 3.0;
		default -> throw new IllegalArgumentException("no bound for type " + type);
		};
		return 1.5 * step / Math.sqrt(12);
	}
}
