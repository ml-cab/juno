package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.lora.LoraAdapter;
import cab.ml.juno.lora.LoraAdapterCatalog;
import cab.ml.juno.lora.LoraAdapterSet;
import cab.ml.juno.lora.LoraSelection;

/**
 * Per-request adapters on the LoRA playback handler (synthetic Qwen2 model, Llama-family handler): a request that
 * selects X computes exactly what a handler loaded with X computes ({@code --lora-play X}), bit for bit; requests
 * with different selections run side by side without mixing.
 */
@DisplayName("Per-request adapters: x_juno_loras = [X] equals --lora-play X")
class LoraPerRequestHandlerTest {

	static final int H = Qwen2LoraTrainableHandlerTest.H;
	static final int HEADS = Qwen2LoraTrainableHandlerTest.HEADS;
	static final int KV_HEADS = Qwen2LoraTrainableHandlerTest.KV_HEADS;

	@TempDir
	Path tmp;

	@AfterEach
	void clear() {
		for (String k : List.of("r1", "r2", "r0"))
			LoraRequestSelections.shared().clear(k);
	}

	/** Adapters on q and v of layer 0 with random non-zero A and B (an initialized adapter has B = 0). */
	static LoraAdapterSet adapters(Path gguf, long seed) throws Exception {
		LoraAdapterSet s = LoraInitializer.create(LlamaConfig.from(GgufReader.open(gguf)), LoraProjection.qv(), 2,
				2f, new Random(seed));
		Random rnd = new Random(seed * 31 + 7);
		for (LoraAdapter a : s.all()) {
			float[] av = a.a();
			float[] bv = a.b();
			for (int i = 0; i < av.length; i++)
				av[i] = (float) rnd.nextGaussian() * 0.2f;
			for (int i = 0; i < bv.length; i++)
				bv[i] = (float) rnd.nextGaussian() * 0.2f;
		}
		return s;
	}

	static float[][] decode(ForwardPassHandler h, ShardContext ctx, String key, int[] tokens) {
		float[][] out = new float[tokens.length][];
		for (int p = 0; p < tokens.length; p++)
			out[p] = h.forward(ForwardRequest.withTokens(key, new int[] { tokens[p] }, p), ctx).logits();
		return out;
	}

	@Test
	@DisplayName("[X] bit-identical to a handler playing X; no selection identical to no adapter; [X] and [Y] interleaved")
	void perRequestEqualsPlayback() throws Exception {
		Path gguf = Qwen2LoraTrainableHandlerTest.buildSyntheticQwen2Gguf(tmp,
				Qwen2LoraTrainableHandlerTest.filled(H, 0.01f),
				Qwen2LoraTrainableHandlerTest.filled(KV_HEADS * (H / HEADS), -0.02f));
		ShardContext ctx = new ShardContext("n0", 0, Qwen2LoraTrainableHandlerTest.LAYERS, true, true,
				Qwen2LoraTrainableHandlerTest.VOCAB, H, HEADS);
		LoraAdapterSet x = adapters(gguf, 1);
		LoraAdapterSet y = adapters(gguf, 2);
		Path xFile = tmp.resolve("x.lora");
		Path yFile = tmp.resolve("y.lora");
		x.save(xFile);
		y.save(yFile);

		ForwardPassHandler playX = ForwardPassHandlerLoader.load(gguf, ctx, CpuMatVec.INSTANCE, LoraAdapterSet.load(xFile));
		ForwardPassHandler playY = ForwardPassHandlerLoader.load(gguf, ctx, CpuMatVec.INSTANCE, LoraAdapterSet.load(yFile));
		ForwardPassHandler plain = ForwardPassHandlerLoader.load(gguf, ctx, CpuMatVec.INSTANCE, LoraAdapterSet.none());
		ForwardPassHandler served = ForwardPassHandlerLoader.load(gguf, ctx, CpuMatVec.INSTANCE, LoraAdapterSet.none());
		assertThat(served).isInstanceOf(LoraServingHandler.class);
		((LoraServingHandler) served).serveAdapters(LoraAdapterCatalog.load(null, "x=" + xFile + ",y=" + yFile));

		int[] tokens = { 3, 17, 42, 5, 99 };
		LoraRequestSelections.shared().set("r1", LoraSelection.of(List.of(new LoraSelection.Entry("x", 1f))));
		LoraRequestSelections.shared().set("r2", LoraSelection.of(List.of(new LoraSelection.Entry("y", 1f))));

		float[][] wantX = decode(playX, ctx, "p1", tokens);
		float[][] wantY = decode(playY, ctx, "p2", tokens);
		float[][] wantBase = decode(plain, ctx, "p0", tokens);
		float[][] gotX = new float[tokens.length][];
		float[][] gotY = new float[tokens.length][];
		for (int p = 0; p < tokens.length; p++) { // interleaved: r1 and r2 alternate on one handler
			gotX[p] = served.forward(ForwardRequest.withTokens("r1", new int[] { tokens[p] }, p), ctx).logits();
			gotY[p] = served.forward(ForwardRequest.withTokens("r2", new int[] { tokens[p] }, p), ctx).logits();
		}
		float[][] gotBase = decode(served, ctx, "r0", tokens);
		for (int p = 0; p < tokens.length; p++) {
			assertThat(gotX[p]).as("x at %d", p).containsExactly(wantX[p]);
			assertThat(gotY[p]).as("y at %d", p).containsExactly(wantY[p]);
			assertThat(gotBase[p]).as("base at %d", p).containsExactly(wantBase[p]);
		}
		assertThat(wantX[4]).isNotEqualTo(wantY[4]); // the adapters do change the output
		assertThat(wantX[4]).isNotEqualTo(wantBase[4]);
	}
}
