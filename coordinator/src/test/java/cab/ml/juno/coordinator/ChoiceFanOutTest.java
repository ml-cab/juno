package cab.ml.juno.coordinator;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;

import org.junit.jupiter.api.Test;

import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

class ChoiceFanOutTest {

	private static InferenceRequest base(Long seed) {
		return InferenceRequest.of("m", List.of(ChatMessage.user("hi")),
				SamplingParams.defaults().withSeed(seed), RequestPriority.HIGH).withContextShift(true);
	}

	private static GenerationResult result(String id, String text) {
		return new GenerationResult(id, text, List.of(1), 3, 1, GenerationResult.StopReason.EOS_TOKEN, Instant.now(),
				Duration.ofMillis(1));
	}

	@Test
	void requests_carry_seeds_s_plus_i_and_keep_everything_else() {
		List<InferenceRequest> reqs = ChoiceFanOut.requests(base(40L), 3);

		assertThat(reqs).extracting(r -> r.samplingParams().seed()).containsExactly(40L, 41L, 42L);
		assertThat(reqs).extracting(InferenceRequest::requestId).doesNotHaveDuplicates();
		assertThat(reqs).allSatisfy(r -> {
			assertThat(r.priority()).isEqualTo(RequestPriority.HIGH);
			assertThat(r.contextShift()).isTrue();
			assertThat(r.messages()).hasSize(1);
		});
	}

	@Test
	void every_choice_keeps_the_grammar_so_response_format_holds_per_choice() {
		var grammar = OpenAiResponseFormat.compile(
				new com.fasterxml.jackson.databind.ObjectMapper().createObjectNode().put("type", "json_object"), null,
				null);
		InferenceRequest b = InferenceRequest.of("m", List.of(ChatMessage.user("hi")),
				SamplingParams.defaults().withGrammar(grammar).withSeed(1L), RequestPriority.NORMAL);

		assertThat(grammar).isNotNull();
		assertThat(ChoiceFanOut.requests(b, 2)).allSatisfy(r -> assertThat(r.samplingParams().grammar()).isSameAs(grammar));
	}

	@Test
	void requests_without_a_seed_stay_unseeded() {
		assertThat(ChoiceFanOut.requests(base(null), 2)).extracting(r -> r.samplingParams().seed())
				.containsExactly(null, null);
	}

	@Test
	void one_choice_is_the_request_itself() {
		InferenceRequest b = base(7L);
		assertThat(ChoiceFanOut.requests(b, 1)).containsExactly(b);
	}

	@Test
	void gather_keeps_index_order_when_results_arrive_out_of_order() {
		List<CompletableFuture<GenerationResult>> futures = List.of(new CompletableFuture<>(),
				new CompletableFuture<>(), new CompletableFuture<>());
		futures.get(2).complete(result("c", "two"));
		futures.get(0).complete(result("a", "zero"));
		futures.get(1).complete(result("b", "one"));

		assertThat(ChoiceFanOut.gather(futures)).extracting(GenerationResult::text).containsExactly("zero", "one",
				"two");
	}

	@Test
	void one_failure_fails_all_and_cancels_the_rest() {
		List<CompletableFuture<GenerationResult>> futures = List.of(new CompletableFuture<>(),
				new CompletableFuture<>(), new CompletableFuture<>());
		futures.get(1).completeExceptionally(new IllegalStateException("boom"));

		assertThatThrownBy(() -> ChoiceFanOut.gather(futures)).isInstanceOf(IllegalStateException.class)
				.hasMessage("boom");
		assertThat(futures.get(0)).isCancelled();
		assertThat(futures.get(2)).isCancelled();
	}

	@Test
	void a_refused_submission_cancels_the_choices_already_submitted() {
		List<CompletableFuture<GenerationResult>> submitted = new ArrayList<>();
		ChoiceFanOut.Submitter submitter = (req, consumer) -> {
			if (submitted.size() == 2)
				throw new RequestScheduler.QueueFullException("full", 1);
			CompletableFuture<GenerationResult> f = new CompletableFuture<>();
			submitted.add(f);
			return f;
		};

		assertThatThrownBy(() -> ChoiceFanOut.submitAll(submitter, ChoiceFanOut.requests(base(1L), 3),
				i -> TokenConsumer.discard())).isInstanceOf(RequestScheduler.QueueFullException.class);
		assertThat(submitted).allSatisfy(f -> assertThat(f).isCancelled());
	}
}
