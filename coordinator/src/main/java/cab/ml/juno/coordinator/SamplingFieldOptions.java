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
package cab.ml.juno.coordinator;

import java.util.Locale;
import java.util.function.UnaryOperator;

/**
 * Server limits for the per-request sampling fields {@code logit_bias} and
 * {@code n}: {@code --max-bias-entries}, {@code --max-choices},
 * {@code --choices-stream}.
 *
 * <p>Each value comes from the flag, else the {@code -D} system property of the
 * environment variable's name, else the environment variable, else the
 * default. An invalid value fails with a message naming the flag.
 */
public final class SamplingFieldOptions {

	public static final String ENV_MAX_BIAS_ENTRIES = "JUNO_MAX_BIAS_ENTRIES";
	public static final String ENV_MAX_CHOICES = "JUNO_MAX_CHOICES";
	public static final String ENV_CHOICES_STREAM = "JUNO_CHOICES_STREAM";

	public static final int DEFAULT_MAX_BIAS_ENTRIES = 300;
	public static final int DEFAULT_MAX_CHOICES = 16;

	/** Order of streamed chunks when a request asks for several choices. */
	public enum ChoicesStream {
		/** Chunks as they are produced, each carrying its choice index. */
		INTERLEAVED,
		/** Choice 0 to its end, then choice 1, and so on. */
		SEQUENTIAL;

		public String flagValue() {
			return name().toLowerCase(Locale.ROOT);
		}

		static ChoicesStream parse(String raw, String source) {
			for (ChoicesStream m : values()) {
				if (m.flagValue().equals(raw.strip().toLowerCase(Locale.ROOT)))
					return m;
			}
			throw new IllegalArgumentException(
					source + " must be interleaved or sequential, got: " + raw);
		}
	}

	private final int maxBiasEntries;
	private final int maxChoices;
	private final ChoicesStream choicesStream;

	private SamplingFieldOptions(int maxBiasEntries, int maxChoices, ChoicesStream choicesStream) {
		this.maxBiasEntries = maxBiasEntries;
		this.maxChoices = maxChoices;
		this.choicesStream = choicesStream;
	}

	public static SamplingFieldOptions defaults() {
		return new SamplingFieldOptions(DEFAULT_MAX_BIAS_ENTRIES, DEFAULT_MAX_CHOICES, ChoicesStream.INTERLEAVED);
	}

	/**
	 * @throws IllegalArgumentException when {@code maxBiasEntries < 0} or
	 *                                  {@code maxChoices < 1}
	 */
	public static SamplingFieldOptions of(int maxBiasEntries, int maxChoices, ChoicesStream choicesStream) {
		if (maxBiasEntries < 0)
			throw new IllegalArgumentException("--max-bias-entries must be >= 0 (0 = off), got: " + maxBiasEntries);
		if (maxChoices < 1)
			throw new IllegalArgumentException("--max-choices must be >= 1 (1 = off), got: " + maxChoices);
		if (choicesStream == null)
			throw new IllegalArgumentException("--choices-stream must be interleaved or sequential");
		return new SamplingFieldOptions(maxBiasEntries, maxChoices, choicesStream);
	}

	/**
	 * Resolve from the flags (each may be null), then system properties, then
	 * the environment, then the defaults.
	 */
	public static SamplingFieldOptions resolve(Integer maxBiasEntriesArg, Integer maxChoicesArg,
			String choicesStreamArg) {
		return resolve(maxBiasEntriesArg, maxChoicesArg, choicesStreamArg, System::getProperty, System::getenv);
	}

	static SamplingFieldOptions resolve(Integer maxBiasEntriesArg, Integer maxChoicesArg, String choicesStreamArg,
			UnaryOperator<String> properties, UnaryOperator<String> environment) {
		int entries = maxBiasEntriesArg != null ? maxBiasEntriesArg
				: parseInt(lookup(ENV_MAX_BIAS_ENTRIES, properties, environment), "--max-bias-entries",
						ENV_MAX_BIAS_ENTRIES, DEFAULT_MAX_BIAS_ENTRIES);
		int choices = maxChoicesArg != null ? maxChoicesArg
				: parseInt(lookup(ENV_MAX_CHOICES, properties, environment), "--max-choices", ENV_MAX_CHOICES,
						DEFAULT_MAX_CHOICES);
		ChoicesStream stream;
		if (choicesStreamArg != null) {
			stream = ChoicesStream.parse(choicesStreamArg, "--choices-stream");
		} else {
			String raw = lookup(ENV_CHOICES_STREAM, properties, environment);
			stream = raw == null ? ChoicesStream.INTERLEAVED
					: ChoicesStream.parse(raw, "--choices-stream (" + ENV_CHOICES_STREAM + ")");
		}
		return of(entries, choices, stream);
	}

	/** Most {@code logit_bias} entries per request; 0 turns the field off. */
	public int maxBiasEntries() {
		return maxBiasEntries;
	}

	/** Highest {@code n}; 1 turns {@code n > 1} off. */
	public int maxChoices() {
		return maxChoices;
	}

	public ChoicesStream choicesStream() {
		return choicesStream;
	}

	public boolean logitBiasEnabled() {
		return maxBiasEntries > 0;
	}

	public boolean multipleChoicesEnabled() {
		return maxChoices > 1;
	}

	private static String lookup(String key, UnaryOperator<String> properties, UnaryOperator<String> environment) {
		String v = properties.apply(key);
		if (v == null || v.isBlank())
			v = environment.apply(key);
		return (v == null || v.isBlank()) ? null : v.strip();
	}

	private static int parseInt(String raw, String flag, String env, int defaultValue) {
		if (raw == null)
			return defaultValue;
		try {
			return Integer.parseInt(raw);
		} catch (NumberFormatException e) {
			throw new IllegalArgumentException(flag + " (" + env + ") must be an integer, got: " + raw);
		}
	}

	@Override
	public boolean equals(Object o) {
		return o instanceof SamplingFieldOptions other && maxBiasEntries == other.maxBiasEntries
				&& maxChoices == other.maxChoices && choicesStream == other.choicesStream;
	}

	@Override
	public int hashCode() {
		return (maxBiasEntries * 31 + maxChoices) * 31 + choicesStream.hashCode();
	}

	@Override
	public String toString() {
		return "--max-bias-entries " + maxBiasEntries + " --max-choices " + maxChoices + " --choices-stream "
				+ choicesStream.flagValue();
	}
}
