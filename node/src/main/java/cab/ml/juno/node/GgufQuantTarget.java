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

import java.util.Arrays;
import java.util.Locale;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * The formats {@code ./juno quantize} writes: every one is a GGUF tensor type that Juno also reads, and nothing else
 * can be chosen. The IQ types are read but not written (they need importance data), and F32, F16 and BF16 are sources,
 * not targets: {@link #parse} refuses all of them by name.
 */
public enum GgufQuantTarget {

	Q8_0(8, 32, 34, 7, 8.5),
	Q6_K(14, 256, 210, 18, 6.5625),
	Q5_1(7, 32, 24, 9, 6.0),
	Q5_K(13, 256, 176, 16, 5.5),
	Q5_0(6, 32, 22, 8, 5.5),
	Q4_1(3, 32, 20, 3, 5.0),
	Q4_K(12, 256, 144, 14, 4.5),
	Q4_0(2, 32, 18, 2, 4.5),
	Q3_K(11, 256, 110, 11, 3.4375),
	Q2_K(10, 256, 84, 10, 2.625);

	/** GGUF tensor type id. */
	public final int type;
	/** Weights per block: a row's length must be a multiple of it. */
	public final int block;
	/** Bytes per block. */
	public final int blockBytes;
	/** The {@code general.file_type} value of a file of mostly this type. */
	public final int fileType;
	/** Encoded bits per weight, scales included. */
	public final double bitsPerWeight;

	private static final Set<String> READ_ONLY = Set.of("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
			"IQ3_S", "IQ4_NL", "IQ4_XS");
	private static final Set<String> SOURCES = Set.of("F32", "F16", "BF16");

	GgufQuantTarget(int type, int block, int blockBytes, int fileType, double bitsPerWeight) {
		this.type = type;
		this.block = block;
		this.blockBytes = blockBytes;
		this.fileType = fileType;
		this.bitsPerWeight = bitsPerWeight;
	}

	/** The target named {@code name}, case ignored; refuses every other name with the reason and the list. */
	public static GgufQuantTarget parse(String name) {
		String n = name == null ? "" : name.strip().toUpperCase(Locale.ROOT);
		for (GgufQuantTarget t : values())
			if (t.name().equals(n))
				return t;
		String why;
		if (READ_ONLY.contains(n))
			why = n + " is read by Juno but quantize cannot write it: IQ formats need importance data";
		else if (SOURCES.contains(n))
			why = n + " is not a quantized format: quantize reads F32, F16 and BF16 weights and writes one of the formats below";
		else
			why = "unknown quantization type '" + name + "'";
		throw new IllegalArgumentException(why + ". Supported: " + names());
	}

	/** The supported names, best precision first. */
	public static String names() {
		return Arrays.stream(values()).map(Enum::name).collect(Collectors.joining(", "));
	}

	/**
	 * The format a tensor gets when its row length is not a multiple of {@link #block}: a 256-weight format falls back
	 * to the 32-weight format of the next precision up; a 32-weight format has none ({@code null}).
	 */
	GgufQuantTarget fallback() {
		return switch (this) {
		case Q2_K, Q3_K -> Q4_0;
		case Q4_K -> Q5_0;
		case Q5_K -> Q5_1;
		case Q6_K -> Q8_0;
		default -> null;
		};
	}

	/** Encoded size of {@code weights} weights (a multiple of {@link #block}). */
	long encodedBytes(long weights) {
		return weights / block * blockBytes;
	}
}
