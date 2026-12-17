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
package cab.ml.juno.sampler;

/**
 * Per-request token bias on raw logits ({@link SamplingParams#logitBias()}).
 *
 * <p>Each biased token's logit gains its bias; a bias of -100 sets it to
 * negative infinity, so the token can never be drawn. A logit already at
 * negative infinity (masked by a grammar) stays there under any bias. An
 * absent bias returns the array untouched without allocating.
 */
public final class LogitBiasStep implements SamplingStep {

	public static final LogitBiasStep INSTANCE = new LogitBiasStep();

	private LogitBiasStep() {
	}

	@Override
	public float[] apply(float[] logits, SamplingParams params, int[] generatedTokens) {
		LogitBias bias = params.logitBias();
		if (!bias.isEmpty())
			bias.applyTo(logits);
		return logits;
	}
}
