package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.registry.QuantizationType;

/**
 * The quantization type the model listings report, from {@code general.file_type}: file-type numbers, not tensor-type
 * numbers, and a mix named by the block type most of its matrices use.
 */
class LlamaConfigQuantizationTest {

	@TempDir
	Path dir;

	private QuantizationType detect(int fileType, String filename) throws IOException {
		SyntheticGguf gguf = new SyntheticGguf().meta("general.architecture", "llama");
		if (fileType >= 0)
			gguf.meta("general.file_type", fileType);
		Path file = gguf.write(dir.resolve(filename));
		try (GgufReader reader = GgufReader.open(file)) {
			return LlamaConfig.detectQuantization(reader, filename);
		}
	}

	@Test
	void fileType30IsIq4XsAndBf16Is32() throws IOException {
		assertThat(detect(30, "a.gguf")).isEqualTo(QuantizationType.IQ4_XS);
		assertThat(detect(32, "b.gguf")).isEqualTo(QuantizationType.BF16);
	}

	@Test
	void blockAndIqFileTypesNameTheirFormat() throws IOException {
		assertThat(detect(3, "a.gguf")).isEqualTo(QuantizationType.Q4_1);
		assertThat(detect(8, "b.gguf")).isEqualTo(QuantizationType.Q5_0);
		assertThat(detect(9, "c.gguf")).isEqualTo(QuantizationType.Q5_1);
		assertThat(detect(19, "d.gguf")).isEqualTo(QuantizationType.IQ2_XXS);
		assertThat(detect(20, "e.gguf")).isEqualTo(QuantizationType.IQ2_XS);
		assertThat(detect(23, "f.gguf")).isEqualTo(QuantizationType.IQ3_XXS);
		assertThat(detect(24, "g.gguf")).isEqualTo(QuantizationType.IQ1_S);
		assertThat(detect(25, "h.gguf")).isEqualTo(QuantizationType.IQ4_NL);
		assertThat(detect(26, "i.gguf")).isEqualTo(QuantizationType.IQ3_S);
		assertThat(detect(31, "j.gguf")).isEqualTo(QuantizationType.IQ1_M);
	}

	@Test
	void aMixIsNamedByItsMainBlockType() throws IOException {
		assertThat(detect(16, "a.gguf")).isEqualTo(QuantizationType.Q5_K_M); // Q5_K_S
		assertThat(detect(21, "b.gguf")).isEqualTo(QuantizationType.Q2_K); // Q2_K_S
		assertThat(detect(22, "c.gguf")).isEqualTo(QuantizationType.IQ3_S); // IQ3_XS mix
		assertThat(detect(27, "d.gguf")).isEqualTo(QuantizationType.IQ3_S); // IQ3_M mix
		assertThat(detect(28, "e.gguf")).isEqualTo(QuantizationType.IQ2_XS); // IQ2_S mix
		assertThat(detect(29, "f.gguf")).isEqualTo(QuantizationType.IQ2_S); // IQ2_M mix
	}

	@Test
	void everyQuantizeTargetReadsBackAsItsFormat() {
		for (GgufQuantTarget target : GgufQuantTarget.values())
			assertThat(LlamaConfig.fromFileType(target.fileType, "out.gguf").displayName())
					.as("file type %d written for %s", target.fileType, target).startsWith(target.name());
	}

	@Test
	void withoutAFileTypeTheFileNameDecides() throws IOException {
		assertThat(detect(-1, "Llama-3.2-1B-Instruct.i1-IQ2_XS.gguf")).isEqualTo(QuantizationType.IQ2_XS);
		assertThat(detect(-1, "Llama-3.2-1B-Instruct.i1-IQ2_XXS.gguf")).isEqualTo(QuantizationType.IQ2_XXS);
		assertThat(detect(-1, "Llama-3.2-1B-Instruct-Q5_1.gguf")).isEqualTo(QuantizationType.Q5_1);
		assertThat(detect(-1, "tinyllama.Q4_K_M.gguf")).isEqualTo(QuantizationType.Q4_K_M);
	}
}
