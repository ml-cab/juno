package cab.ml.juno.player;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.UnsupportedModelException;

/**
 * The adapter profile and dataset report on a real embedding model (all-MiniLM-L6-v2) and a Q&amp;A set with a
 * planted near-duplicate (#11 rephrases #0) and a planted outlier (#12, a bread recipe among billing questions).
 * Skipped without the model file.
 */
@DisplayName("Adapter profile on all-MiniLM-L6-v2")
class LoraProfilerLiveTest {

	@TempDir
	Path dir;

	static Path model(String file) {
		String p = System.getProperty("juno.models.dir");
		if (p == null || p.isBlank())
			p = System.getenv("JUNO_MODELS_DIR");
		Path d = p == null || p.isBlank() ? Path.of(System.getProperty("user.home"), ".cache", "juno", "models")
				: Path.of(p);
		return d.resolve(file);
	}

	static List<String> questions() throws Exception {
		Path f = Path.of(LoraProfilerLiveTest.class.getResource("/lora-profile/billing-qa.json").toURI());
		return LoraQaFile.load(f).stream().map(LoraQaFile.Pair::q).toList();
	}

	@Test
	@DisplayName("report flags the planted pair and the outlier; profile written, merged on reopen, other encoders refused")
	void profileAndReport() throws Exception {
		Path minilm = model("all-MiniLM-L6-v2-Q8_0.gguf");
		assumeTrue(Files.exists(minilm), "model file not present: " + minilm);
		Path adapter = dir.resolve("billing.lora");
		List<String> qs = questions();

		LoraProfiler profiler = LoraProfiler.open(minilm, adapter, LoraProfileOptions.defaults());
		assertThat(profiler.encoderId()).isEqualTo("all-minilm-l6-v2");
		LoraProfiler.Batch batch = profiler.before(qs);
		LoraDatasetReport r = batch.report();
		r.summary(10).forEach(System.out::println);
		assertThat(Files.exists(LoraDatasetReport.pathFor(adapter))).isTrue();
		assertThat(r.duplicates()).extracting(p -> p.first() + "-" + p.second()).containsExactly("0-11");
		assertThat(r.outliers()).extracting(LoraDatasetReport.Outlier::index).first().isEqualTo(12);

		assertThat(profiler.writeProfile()).isNull(); // nothing trained yet
		profiler.trained(batch);
		Path pf = profiler.writeProfile();
		LoraProfile p = LoraProfile.read(pf);
		assertThat(p.exampleCount()).isEqualTo(13);
		assertThat(p.dimensions()).isEqualTo(384);
		float[] billing = profiler.embed("I need a copy of last month's invoice");
		float[] other = profiler.embed("Which telescope should I buy to see Saturn's rings?");
		assertThat(p.cosine("all-minilm-l6-v2", billing)).isGreaterThan(p.cosine("all-minilm-l6-v2", other) + 0.2);

		LoraProfiler again = LoraProfiler.open(minilm, adapter, LoraProfileOptions.defaults());
		assertThat(again.hasPriorProfile()).isTrue();
		again.trained(again.before(List.of("Do you offer discounts for nonprofits?")));
		assertThat(LoraProfile.read(again.writeProfile()).exampleCount()).isEqualTo(14);

		Path bge = model("bge-small-en-v1.5-q8_0.gguf");
		if (Files.exists(bge))
			assertThatThrownBy(() -> LoraProfiler.open(bge, adapter, LoraProfileOptions.defaults()))
					.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("all-minilm-l6-v2")
					.hasMessageContaining("bge-small-en-v1.5");
	}

	@Test
	@DisplayName("groups:auto on three topics (11 billing, 7 cooking, 7 hardware): three clusters of five or more")
	void autoGroupsOnThreeTopics() throws Exception {
		Path minilm = model("all-MiniLM-L6-v2-Q8_0.gguf");
		assumeTrue(Files.exists(minilm), "model file not present: " + minilm);
		List<String> qs = new java.util.ArrayList<>(questions().subList(0, 11));
		qs.addAll(List.of("How long should I knead pizza dough?", "What temperature do I roast a chicken at?",
				"Can I freeze cooked rice?", "How do I make a creamy tomato soup?", "What spices go into a curry?",
				"How do I keep pasta from sticking together?", "How long do I boil an egg for a soft yolk?",
				"Which graphics card fits a small case?", "How much RAM do I need for video editing?",
				"Why is my laptop fan so loud?", "Should I buy an SSD or a hard drive?", "How do I reset my router?",
				"What power supply wattage does my PC need?", "Is my monitor's refresh rate set correctly?"));
		LoraProfiler profiler = LoraProfiler.open(minilm, dir.resolve("mixed.lora"), LoraProfileOptions.defaults());
		LoraDatasetReport r = profiler.before(qs).report();
		r.summary(5).forEach(System.out::println);
		assertThat(r.clusters()).hasSizeGreaterThanOrEqualTo(3);
		assertThat(r.clusters().subList(0, 3)).allMatch(c -> c.size() >= 5);
	}

	@Test
	@DisplayName("a reranker or a chat model is refused as --profile-model")
	void refusesNonEmbeddingModels() {
		Path reranker = model("bge-reranker-base-Q8_0.gguf");
		if (Files.exists(reranker))
			assertThatThrownBy(() -> LoraProfiler.open(reranker, dir.resolve("a.lora"), LoraProfileOptions.defaults()))
					.isInstanceOf(UnsupportedModelException.class).hasMessageContaining("reranker");
		Path chat = model("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
		if (Files.exists(chat))
			assertThatThrownBy(() -> LoraProfiler.open(chat, dir.resolve("a.lora"), LoraProfileOptions.defaults()))
					.isInstanceOf(UnsupportedModelException.class).hasMessageContaining("generates text");
	}

	@Test
	@DisplayName("a paragraph longer than the context is embedded in pieces, not refused")
	void longExample() throws Exception {
		Path minilm = model("all-MiniLM-L6-v2-Q8_0.gguf");
		assumeTrue(Files.exists(minilm), "model file not present: " + minilm);
		LoraProfiler profiler = LoraProfiler.open(minilm, dir.resolve("long.lora"), LoraProfileOptions.defaults());
		String para = "invoice payment refund ".repeat(400);
		assertThat(profiler.embed(para)).hasSize(384);
		assertThat(LoraProfiler.textExamples("a\nb\n\nc")).containsExactly("a\nb", "c");
		assertThat(LoraProfiler.textExamples("a\nb\nc")).containsExactly("a", "b", "c");
	}
}
