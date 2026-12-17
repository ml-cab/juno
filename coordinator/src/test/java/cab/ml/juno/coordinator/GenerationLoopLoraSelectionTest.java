package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.kvcache.CpuKVCache;
import cab.ml.juno.kvcache.GpuKVCache;
import cab.ml.juno.kvcache.KVCacheManager;
import cab.ml.juno.lora.LoraSelection;
import cab.ml.juno.node.InferencePipeline;
import cab.ml.juno.node.LoraRequestSelections;
import cab.ml.juno.sampler.Sampler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.SimpleTokenizer;

/**
 * x_juno_loras through the generation loop: every forward pass of a request sees its selection under the key it
 * runs with; a session that keeps its adapters reuses its KV, one that changes them starts from position 0; a
 * stateless request leaves no selection behind.
 */
@DisplayName("GenerationLoop: per-request adapter selection and session KV")
class GenerationLoopLoraSelectionTest {

	record Call(String key, int startPos, String selection) {
	}

	static final class RecordingPipeline implements InferencePipeline {
		final List<Call> calls = new CopyOnWriteArrayList<>();
		final List<String> evicted = new CopyOnWriteArrayList<>();

		@Override
		public float[] forward(String requestId, int[] tokens, int startPos) {
			calls.add(new Call(requestId, startPos, LoraRequestSelections.shared().get(requestId).key()));
			float[] logits = new float[1000];
			logits[42] = 100f;
			return logits;
		}

		@Override
		public void evict(String requestId) {
			evicted.add(requestId);
		}

		@Override
		public int vocabSize() {
			return 1000;
		}
	}

	static final LoraSelection X = LoraSelection.of(List.of(new LoraSelection.Entry("x", 1f)));
	static final LoraSelection Y = LoraSelection.of(List.of(new LoraSelection.Entry("y", 0.5f)));

	final KVCacheManager kvCache = new KVCacheManager(new GpuKVCache(64 * 1024 * 1024), new CpuKVCache(1000));
	final SimpleTokenizer tokenizer = new SimpleTokenizer();

	InferenceRequest turn(String session, List<ChatMessage> messages, LoraSelection loras) {
		return InferenceRequest.ofSession(session, "llama3-8b", messages, SamplingParams.defaults().withMaxTokens(3),
				RequestPriority.NORMAL).withLoras(loras);
	}

	static List<ChatMessage> twoTurns() {
		List<ChatMessage> m = new ArrayList<>();
		m.add(ChatMessage.user("hello my name is dima"));
		m.add(ChatMessage.assistant("nice to meet you"));
		m.add(ChatMessage.user("what is my name?"));
		return m;
	}

	@Test
	@DisplayName("same adapters: turn 2 reuses the session KV, every pass sees [x]")
	void sameSelectionReusesKv() {
		RecordingPipeline p = new RecordingPipeline();
		GenerationLoop loop = new GenerationLoop(tokenizer, Sampler.create(), p, kvCache);
		String s = UUID.randomUUID().toString();
		loop.generate(turn(s, List.of(ChatMessage.user("hello my name is dima")), X), TokenConsumer.discard());
		p.calls.clear();
		loop.generate(turn(s, twoTurns(), X), TokenConsumer.discard());
		assertThat(p.calls).allMatch(c -> c.key().equals(s) && c.selection().equals("x:1.0"));
		assertThat(p.calls.stream().mapToInt(Call::startPos).min().orElseThrow()).isGreaterThan(0);
		loop.evictSession(s);
		assertThat(LoraRequestSelections.shared().get(s)).isEqualTo(LoraSelection.NONE);
	}

	@Test
	@DisplayName("changed adapters: the session KV is dropped and turn 2 prefills from 0 under [y]")
	void changedSelectionDropsKv() {
		RecordingPipeline p = new RecordingPipeline();
		GenerationLoop loop = new GenerationLoop(tokenizer, Sampler.create(), p, kvCache);
		String s = UUID.randomUUID().toString();
		loop.generate(turn(s, List.of(ChatMessage.user("hello my name is dima")), X), TokenConsumer.discard());
		p.calls.clear();
		p.evicted.clear();
		loop.generate(turn(s, twoTurns(), Y), TokenConsumer.discard());
		assertThat(p.evicted).contains(s);
		assertThat(p.calls).allMatch(c -> c.selection().equals("y:0.5"));
		assertThat(p.calls.stream().mapToInt(Call::startPos).min().orElseThrow()).isZero();
		loop.evictSession(s);
	}

	@Test
	@DisplayName("stateless: the request's passes see its selection; none is left behind afterwards")
	void statelessClears() {
		RecordingPipeline p = new RecordingPipeline();
		GenerationLoop loop = new GenerationLoop(tokenizer, Sampler.create(), p, kvCache);
		InferenceRequest r = InferenceRequest.of("llama3-8b", List.of(ChatMessage.user("hi there")),
				SamplingParams.defaults().withMaxTokens(3), RequestPriority.NORMAL).withLoras(X);
		loop.generate(r, TokenConsumer.discard());
		assertThat(p.calls).isNotEmpty().allMatch(c -> c.selection().equals("x:1.0"));
		assertThat(LoraRequestSelections.shared().get(r.requestId())).isEqualTo(LoraSelection.NONE);
	}

	@Test
	@DisplayName("n > 1 choices carry the selection")
	void fanOutCarriesSelection() {
		InferenceRequest base = InferenceRequest.of("m", List.of(ChatMessage.user("q")),
				SamplingParams.defaults().withSeed(7L), RequestPriority.NORMAL).withLoras(Y);
		assertThat(ChoiceFanOut.requests(base, 3)).allMatch(r -> r.loras().equals(Y));
	}
}
