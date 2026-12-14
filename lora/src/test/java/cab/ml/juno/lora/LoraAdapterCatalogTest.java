package cab.ml.juno.lora;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@DisplayName("Per-request adapter selection: --lora-serve, x_juno_loras, the catalog")
class LoraAdapterCatalogTest {

	@TempDir
	Path dir;

	static LoraAdapterSet set(long seed) {
		Random rnd = new Random(seed);
		LoraAdapterSet s = new LoraAdapterSet();
		float[] a = new float[2 * 4];
		float[] b = new float[4 * 2];
		for (int i = 0; i < a.length; i++)
			a[i] = (float) rnd.nextGaussian();
		for (int i = 0; i < b.length; i++)
			b[i] = (float) rnd.nextGaussian();
		s.add(0, "wq", LoraAdapter.fromWeights(2, 4, 4, 2f, a, b));
		return s;
	}

	Path saved(String name, long seed) throws Exception {
		Path p = dir.resolve(name + ".lora");
		set(seed).save(p);
		return p;
	}

	static float[] delta(LoraAdapterSet s, float[] x) {
		LoraAdapter a = s.get(0, "wq");
		return a == null ? new float[4] : a.forward(x);
	}

	@Test
	@DisplayName("--lora-serve parses name=path[:scale] entries; names are unique and plain")
	void parseServe() {
		List<LoraServeSpec.Entry> e = LoraServeSpec.parse("billing=/a/billing.lora,cooking=/a/c.lora:0.5");
		assertThat(e).containsExactly(new LoraServeSpec.Entry("billing", Path.of("/a/billing.lora"), 1.0f),
				new LoraServeSpec.Entry("cooking", Path.of("/a/c.lora"), 0.5f));
		assertThatThrownBy(() -> LoraServeSpec.parse("a=/x.lora,a=/y.lora")).hasMessageContaining("--lora-serve")
				.hasMessageContaining("'a'");
		assertThatThrownBy(() -> LoraServeSpec.parse("/x.lora")).hasMessageContaining("name=path");
		assertThatThrownBy(() -> LoraServeSpec.parse("=/x.lora")).hasMessageContaining("name=path");
		assertThatThrownBy(() -> LoraServeSpec.parse(" ")).hasMessageContaining("--lora-serve");
	}

	@Test
	@DisplayName("a selection: names and scales, canonical key; blank or repeated names and bad scales refused")
	void selection() {
		LoraSelection s = LoraSelection.of(List.of(new LoraSelection.Entry("b", 1f), new LoraSelection.Entry("a", 0.5f)));
		assertThat(s.key()).isEqualTo("b:1.0,a:0.5");
		assertThat(LoraSelection.NONE.isEmpty()).isTrue();
		assertThatThrownBy(() -> LoraSelection.of(List.of(new LoraSelection.Entry(" ", 1f))))
				.hasMessageContaining("name");
		assertThatThrownBy(() -> LoraSelection.of(List.of(new LoraSelection.Entry("a", 1f), new LoraSelection.Entry("a", 2f))))
				.hasMessageContaining("'a'");
		assertThatThrownBy(() -> LoraSelection.of(List.of(new LoraSelection.Entry("a", Float.NaN))))
				.hasMessageContaining("scale");
	}

	@Test
	@DisplayName("one adapter at scale 1.0, no overlay: the very set --lora-play would play (bit-identical)")
	void singleIsTheSameSet() throws Exception {
		LoraAdapterCatalog c = LoraAdapterCatalog.load(null, "billing=" + saved("billing", 1) + ",cooking=" + saved("cooking", 2));
		LoraAdapterSet played = LoraPlaySpec.loadAndMerge(dir.resolve("billing.lora").toString());
		float[] x = { 0.1f, -0.2f, 0.3f, 0.4f };
		assertThat(delta(c.resolve(LoraSelection.of(List.of(new LoraSelection.Entry("billing", 1f)))), x))
				.containsExactly(delta(played, x));
		assertThat(c.names()).containsExactly("billing", "cooking");
	}

	@Test
	@DisplayName("no selection: the overlay, or no adapter at all; a selection adds to the overlay")
	void overlayAndBase() throws Exception {
		LoraAdapterSet overlay = set(9);
		LoraAdapterCatalog none = LoraAdapterCatalog.load(null, "billing=" + saved("billing", 1));
		assertThat(none.resolve(LoraSelection.NONE).size()).isZero();
		LoraAdapterCatalog withOverlay = LoraAdapterCatalog.load(overlay, "billing=" + saved("billing", 1));
		assertThat(withOverlay.resolve(LoraSelection.NONE)).isSameAs(overlay);
		float[] x = { 1f, 2f, 3f, 4f };
		float[] both = delta(withOverlay.resolve(LoraSelection.of(List.of(new LoraSelection.Entry("billing", 1f)))), x);
		float[] o = delta(overlay, x);
		float[] b = delta(set(1), x);
		for (int i = 0; i < 4; i++)
			assertThat(both[i]).isCloseTo(o[i] + b[i], org.assertj.core.api.Assertions.within(1e-4f));
	}

	@Test
	@DisplayName("scales multiply (flag x request); each distinct selection is merged once and cached")
	void scalesAndCache() throws Exception {
		LoraAdapterCatalog c = LoraAdapterCatalog.load(null, "half=" + saved("half", 3) + ":0.5,b=" + saved("b", 4));
		LoraSelection s = LoraSelection.of(List.of(new LoraSelection.Entry("half", 2f)));
		LoraAdapterSet r1 = c.resolve(s);
		assertThat(c.resolve(LoraSelection.of(List.of(new LoraSelection.Entry("half", 2f))))).isSameAs(r1);
		float[] x = { 1f, 0f, -1f, 2f };
		assertThat(delta(r1, x)).containsExactly(delta(set(3), x)); // 0.5 x 2 = 1: the file as saved
		LoraAdapterSet two = c.resolve(LoraSelection.of(List.of(new LoraSelection.Entry("half", 1f),
				new LoraSelection.Entry("b", 1f))));
		assertThat(two).isNotSameAs(r1);
	}

	@Test
	@DisplayName("an unknown name is refused naming it and the served names")
	void unknownName() throws Exception {
		LoraAdapterCatalog c = LoraAdapterCatalog.load(null, "billing=" + saved("billing", 1));
		assertThatThrownBy(() -> c.validate(LoraSelection.of(List.of(new LoraSelection.Entry("cooking", 1f)))))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("cooking")
				.hasMessageContaining("billing");
	}
}
