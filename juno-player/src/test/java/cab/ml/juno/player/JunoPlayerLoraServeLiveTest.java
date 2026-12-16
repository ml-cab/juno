package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraSelection;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.LoraInitializer;
import cab.ml.juno.node.LoraProjection;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * JunoPlayer.loraServe on TinyLlama: a call that selects adapter X answers exactly what a player built with
 * loraPlayPath(X) answers (greedy). The adapter is random and non-zero, so it changes the answer. Skipped without
 * the model file.
 */
@DisplayName("JunoPlayer: chat(..., loras) equals loraPlayPath on TinyLlama")
class JunoPlayerLoraServeLiveTest {

	@TempDir
	Path dir;

	@Test
	void perCallEqualsPlayback() throws Exception {
		Path model = LoraProfilerLiveTest.model("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
		assumeTrue(Files.exists(model), "model file not present: " + model);
		LoraAdapterSet x;
		try (GgufReader r = GgufReader.open(model)) {
			x = LoraInitializer.create(LlamaConfig.from(r), LoraProjection.qv(), 4, 4f, new Random(5));
		}
		Random rnd = new Random(11);
		for (LoraAdapter a : x.all()) {
			float[] b = a.b();
			for (int i = 0; i < b.length; i++)
				b[i] = (float) rnd.nextGaussian() * 0.5f;
		}
		Path xFile = dir.resolve("x.lora");
		x.save(xFile);

		List<ChatMessage> q = List.of(ChatMessage.user("Name three colours."));
		SamplingParams greedy = SamplingParams.deterministic().withMaxTokens(16);
		String played;
		try (JunoPlayer p = JunoPlayer.builder(model).loraPlayPath(xFile).build()) {
			played = p.chat(q, greedy).text();
		} finally {
			System.clearProperty(cab.ml.juno.node.LoraMmqPolicy.PLAY_PATH_PROPERTY);
		}
		try (JunoPlayer s = JunoPlayer.builder(model).loraServe("x=" + xFile).build()) {
			String served = s.chat(q, greedy, LoraSelection.of(List.of(new LoraSelection.Entry("x", 1f)))).text();
			String base = s.chat(q, greedy).text();
			assertThat(served).isEqualTo(played);
			assertThat(base).isNotEqualTo(served);
			assertThatThrownBy(() -> s.chat(q, greedy, LoraSelection.of(List.of(new LoraSelection.Entry("y", 1f)))))
					.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("'y'");
		} finally {
			System.clearProperty(cab.ml.juno.node.LoraMmqPolicy.SERVE_PROPERTY);
			cab.ml.juno.node.LoraRequestSelections.shared().serve(List.of());
		}
	}
}
