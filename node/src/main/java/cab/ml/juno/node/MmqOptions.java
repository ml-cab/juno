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
 * Policy for packed weights on the device ({@code --mmq} / {@code JUNO_MMQ}).
 *
 * <p>When enabled on CUDA, a weight matrix whose format has a packed kernel ({@link MmqLayout}) stays in its GGUF
 * blocks on the device: integer dot-product GEMVs multiply it for decode and up to 8 rows, a tiled GEMM for wider
 * prefill windows. Every other matrix is expanded to FP16, which {@link ExpandedWeightsNotice} says once per model.
 * {@link Mode#OFF} expands them all: a debugging baseline. The default is {@link Mode#AUTO}: on wherever CUDA is
 * present, nothing elsewhere. LoRA training keeps no weights packed ({@link LoraMmqPolicy}).
 */
public final class MmqOptions {

	public static final String ENV_PROPERTY = "JUNO_MMQ";
	/** The formats of {@link MmqLayout}, as the help texts name them. */
	public static final String PACKED_FORMATS = "Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL";
	/** Start of the line a handler logs when it uploads weights packed. */
	public static final String ENABLED_NOTICE = "Fused packed-weight MMQ enabled";
	public static final String OFF = "off";
	public static final String ON = "on";
	public static final String AUTO = "auto";

	public enum Mode {
		OFF, ON, AUTO
	}

	private final Mode mode;

	private MmqOptions(Mode mode) {
		this.mode = mode;
	}

	public static MmqOptions off() {
		return new MmqOptions(Mode.OFF);
	}

	public static MmqOptions on() {
		return new MmqOptions(Mode.ON);
	}

	public static MmqOptions auto() {
		return new MmqOptions(Mode.AUTO);
	}

	/**
	 * Parse CLI / env value: {@code on|off|auto}.
	 *
	 * @param spec raw value; blank → {@code auto}, the default
	 */
	public static MmqOptions parse(String spec) {
		if (spec == null || spec.isBlank())
			return auto();
		String s = spec.strip().toLowerCase(Locale.ROOT);
		return switch (s) {
		case OFF, "0", "false", "no" -> off();
		case ON, "1", "true", "yes" -> on();
		case AUTO -> auto();
		default -> throw new IllegalArgumentException(
				"--mmq must be on|off|auto (got " + spec + ")");
		};
	}

	/** Reads {@link #ENV_PROPERTY} (system property, falling back to the env var); defaults to {@code auto}. */
	public static MmqOptions fromEnv() {
		return parse(firstNonBlank(System.getProperty(ENV_PROPERTY), System.getenv(ENV_PROPERTY)));
	}

	private static String firstNonBlank(String a, String b) {
		if (a != null && !a.isBlank())
			return a;
		if (b != null && !b.isBlank())
			return b;
		return null;
	}

	/**
	 * What {@link #fromEnv()} comes to on this machine, for a report: {@code packed}; {@code FP16} with the reason no
	 * weights stay packed; or {@code none} without a CUDA device. Loads the kernels to know.
	 */
	public static String effective() {
		if (!CudaAvailability.isAvailable())
			return "none: no CUDA device";
		if (!fromEnv().preferMmq())
			return "FP16: --mmq off";
		return Q4KMmqKernel.isAvailable() && Q4KMmqKernel.tryLoad() != null ? "packed"
				: "FP16: the packed kernels did not load";
	}

	public Mode mode() {
		return mode;
	}

	/**
	 * Whether this process should try to keep weights packed.
	 *
	 * <p>{@code AUTO} enables when CUDA runtime is present; kernel load failures
	 * fall back to FP16 at upload time.
	 */
	public boolean preferMmq() {
		return switch (mode) {
		case OFF -> false;
		case ON -> true;
		case AUTO -> CudaAvailability.isAvailable();
		};
	}

	public String policyLabel() {
		return mode.name().toLowerCase(Locale.ROOT);
	}
}
