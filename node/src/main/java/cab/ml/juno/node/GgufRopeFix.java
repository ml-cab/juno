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
package cab.ml.juno.node;

import java.util.Locale;

/**
 * {@code --ggufRopeFix true|false} (default true): corrects, at load and in memory only, the rotary metadata of
 * published GGUF files known to state it wrongly. The file is never changed. A correction applies only to an exact
 * defect signature (architecture, the stored base, linear scaling declared without a factor); any other file is read
 * as it is, and a linear declaration without a factor that matches no signature is still refused.
 *
 * <p>
 * Known defect: every public gte-multilingual-reranker-base GGUF ({@code new}) stores
 * {@code rope.freq_base 165369.25} (20000 x 8^(64/63), a folded NTK base) with {@code rope.scaling.type linear} and no
 * factor. The model's published configuration is base 160000 with a linear factor 8^(2/64) = 1.0671404006768237;
 * scored on the stored base the model drifts by about 2% of its score range.
 *
 * <p>
 * {@code ConsoleMain} sets the system property {@value #PROPERTY}; the launchers export {@value #ENV}.
 */
public final class GgufRopeFix {

	/** The system property carrying {@code --ggufRopeFix}. */
	public static final String PROPERTY = "juno.ggufRopeFix";

	/** The environment variable the launchers export for {@code --ggufRopeFix}. */
	public static final String ENV = "JUNO_GGUF_ROPE_FIX";

	/** A correction: the base and linear factor to use instead of the file's. */
	public record Correction(String model, float base, float factor) {
	}

	private static final float GTE_STORED_BASE = 165369.25f;
	private static final Correction GTE = new Correction("gte-multilingual-reranker-base", 160000f,
			(float) 1.0671404006768237);

	private GgufRopeFix() {
	}

	/**
	 * Parses a {@code --ggufRopeFix} value; {@code null} or blank is {@code true}.
	 *
	 * @throws IllegalArgumentException naming the flag and the accepted values
	 */
	public static boolean parse(String value) {
		if (value == null || value.isBlank())
			return true;
		return switch (value.trim().toLowerCase(Locale.ROOT)) {
		case "true" -> true;
		case "false" -> false;
		default -> throw new IllegalArgumentException(
				"--ggufRopeFix " + value + ": expected true or false (system property " + PROPERTY + ")");
		};
	}

	/** Whether this process corrects known files: {@value #PROPERTY}, else {@value #ENV}, else true. */
	public static boolean enabled() {
		String value = System.getProperty(PROPERTY);
		return parse(value != null ? value : System.getenv(ENV));
	}

	/**
	 * The correction for a file's rotary metadata, or {@code null} when it matches no known defect.
	 *
	 * @param arch        {@code general.architecture}
	 * @param base        the stored {@code rope.freq_base}
	 * @param scalingType the stored {@code rope.scaling.type}, {@code null} when absent
	 * @param factor      the stored {@code rope.scaling.factor}, NaN when absent
	 */
	public static Correction known(String arch, float base, String scalingType, float factor) {
		if ("new".equals(arch) && base == GTE_STORED_BASE && "linear".equals(scalingType) && Float.isNaN(factor))
			return GTE;
		return null;
	}
}
