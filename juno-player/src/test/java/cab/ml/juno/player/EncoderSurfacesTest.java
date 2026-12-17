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

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.player.EncoderSurfaces.Flags;
import cab.ml.juno.player.EncoderSurfaces.Mode;

/** Which surfaces run an embedding model, which refuse it, and which flags only print a notice. */
@DisplayName("EncoderSurfaces")
class EncoderSurfacesTest {

	private static Flags plain() {
		return new Flags(false, false, null, null, true, null, null, null);
	}

	@Test
	@DisplayName("local mode with no conflicting flag runs, without notices")
	void localRuns() {
		EncoderSurfaces.Decision d = EncoderSurfaces.decide(Mode.LOCAL, plain(), "bge.gguf");
		assertThat(d.refusal()).isNull();
		assertThat(d.notices()).isEmpty();
	}

	@Test
	@DisplayName("cluster, LoRA training, merge and the standalone coordinator refuse, naming the model and ./juno local")
	void generatingModesRefuse() {
		for (Mode m : new Mode[] { Mode.CLUSTER, Mode.LORA_TRAIN, Mode.MERGE, Mode.COORDINATOR }) {
			EncoderSurfaces.Decision d = EncoderSurfaces.decide(m, plain(), "bge.gguf");
			assertThat(d.refusal()).as(m.name()).contains("bge.gguf").contains("embedding model").contains("./juno local");
		}
	}

	@Test
	@DisplayName("--lora-play, --mmproj-path, --schedule continuous and --prefill-batch refuse, naming the flag")
	void conflictingFlagsRefuse() {
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(true, false, null, null, true, null, null, null), "m")
				.refusal()).contains("--lora-play");
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, true, null, null, true, null, null, null), "m")
				.refusal()).contains("--mmproj-path");
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, "continuous", null, true, null, null, null),
				"m").refusal()).contains("--schedule continuous");
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, null, 64, true, null, null, null), "m")
				.refusal()).contains("--prefill-batch");
	}

	@Test
	@DisplayName("--schedule static is accepted silently: it is what an encoder does anyway")
	void staticScheduleAccepted() {
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, "static", null, true, null, null, null), "m")
				.refusal()).isNull();
	}

	@Test
	@DisplayName("--gpu-layers, --parallel above 1 and --pooling print one notice each")
	void noticeFlags() {
		EncoderSurfaces.Decision d = EncoderSurfaces.decide(Mode.LOCAL,
				new Flags(false, false, null, null, true, "99", 4, "mean"), "m");
		assertThat(d.refusal()).isNull();
		assertThat(d.notices()).hasSize(3);
		assertThat(d.notices().get(0)).contains("--gpu-layers").contains("CPU");
		assertThat(d.notices().get(1)).contains("--parallel");
		assertThat(d.notices().get(2)).contains("--pooling").contains("x_juno_pooling");
	}

	@Test
	@DisplayName("--gpu-layers 0, --cpu and --parallel 1 need no notice")
	void quietFlags() {
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, null, null, true, "0", 1, null), "m")
				.notices()).isEmpty();
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, null, null, false, "99", null, null), "m")
				.notices()).isEmpty();
	}

	@Test
	@DisplayName("a reranker gets the same decisions, worded for a reranker")
	void rerankerWording() {
		String cluster = EncoderSurfaces.decide(Mode.CLUSTER, plain(), "rr.gguf", true).refusal();
		assertThat(cluster).contains("rr.gguf is a reranker").contains("/v1/rerank").doesNotContain("embedding");
		assertThat(EncoderSurfaces.decide(Mode.LORA_TRAIN, plain(), "rr.gguf", true).refusal()).contains("reranker");
		assertThat(EncoderSurfaces.decide(Mode.LOCAL, plain(), "rr.gguf", true).refusal()).isNull();
		var notices = EncoderSurfaces.decide(Mode.LOCAL, new Flags(false, false, null, null, true, "99", 4, "mean"),
				"rr.gguf", true).notices();
		assertThat(notices).hasSize(3);
		assertThat(String.join(" ", notices)).contains("rerankers run on the CPU").contains("rerank requests")
				.contains("classification head").doesNotContain("embedding");
	}
}
