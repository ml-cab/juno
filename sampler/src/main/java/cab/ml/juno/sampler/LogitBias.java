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

import java.util.Arrays;
import java.util.Map;

/**
 * Immutable per-request token bias: values added to chosen tokens' logits
 * before sampling.
 *
 * <p>Held as two parallel arrays sorted by token id, so applying it touches
 * only the biased entries and boxes nothing. A bias of {@link #MIN} bans the
 * token outright; any other value is added to its logit. A bias cannot lift a
 * token another constraint has already masked.
 */
public final class LogitBias {

	/** Lowest accepted bias; it bans the token. */
	public static final float MIN = -100f;
	/** Highest accepted bias. */
	public static final float MAX = 100f;

	/** No bias: the default of every request. */
	public static final LogitBias NONE = new LogitBias(new int[0], new float[0]);

	private final int[] tokenIds;
	private final float[] biases;

	private LogitBias(int[] tokenIds, float[] biases) {
		this.tokenIds = tokenIds;
		this.biases = biases;
	}

	/**
	 * @param bias token id to bias; {@code null} or empty gives {@link #NONE}
	 * @throws IllegalArgumentException on a null entry, a negative token id, or
	 *                                  a bias outside [-100, 100]
	 */
	public static LogitBias of(Map<Integer, Float> bias) {
		if (bias == null || bias.isEmpty())
			return NONE;
		int[] ids = new int[bias.size()];
		int n = 0;
		for (Map.Entry<Integer, Float> e : bias.entrySet()) {
			Integer id = e.getKey();
			Float value = e.getValue();
			if (id == null || value == null)
				throw new IllegalArgumentException("logit bias entries must have a token id and a value");
			if (id < 0)
				throw new IllegalArgumentException("logit bias token id must be >= 0, got: " + id);
			if (!(value >= MIN && value <= MAX))
				throw new IllegalArgumentException(
						"logit bias for token id " + id + " must be -100..100, got: " + value);
			ids[n++] = id;
		}
		Arrays.sort(ids);
		float[] values = new float[ids.length];
		for (int i = 0; i < ids.length; i++)
			values[i] = bias.get(ids[i]);
		return new LogitBias(ids, values);
	}

	public boolean isEmpty() {
		return tokenIds.length == 0;
	}

	public int size() {
		return tokenIds.length;
	}

	/** The i-th biased token id, ascending. */
	public int tokenId(int i) {
		return tokenIds[i];
	}

	/** The bias of {@link #tokenId(int)}. */
	public float bias(int i) {
		return biases[i];
	}

	/** Highest biased token id, or -1 when empty. */
	public int maxTokenId() {
		return tokenIds.length == 0 ? -1 : tokenIds[tokenIds.length - 1];
	}

	/**
	 * Applies the bias in place. Ids at or beyond {@code logits.length} are
	 * skipped; the request surfaces reject them before a request is queued.
	 */
	void applyTo(float[] logits) {
		for (int i = 0; i < tokenIds.length; i++) {
			int id = tokenIds[i];
			if (id >= logits.length)
				break;
			float b = biases[i];
			logits[id] = b <= MIN ? Float.NEGATIVE_INFINITY : logits[id] + b;
		}
	}

	@Override
	public boolean equals(Object o) {
		return o instanceof LogitBias other && Arrays.equals(tokenIds, other.tokenIds)
				&& Arrays.equals(biases, other.biases);
	}

	@Override
	public int hashCode() {
		return 31 * Arrays.hashCode(tokenIds) + Arrays.hashCode(biases);
	}

	@Override
	public String toString() {
		StringBuilder sb = new StringBuilder("LogitBias{");
		for (int i = 0; i < tokenIds.length; i++) {
			if (i > 0)
				sb.append(", ");
			sb.append(tokenIds[i]).append('=').append(biases[i]);
		}
		return sb.append('}').toString();
	}
}
