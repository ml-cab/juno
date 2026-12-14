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
 * How {@link GgufReader#tensorRaw(String)} holds a model's packed weights, process-wide: {@code on} maps the model
 * file and the kernels read the weights in place from the operating system's page cache (no copy; processes on one
 * file share its pages); {@code off} reads every tensor into native memory outside the Java heap. Set by
 * {@code --mmap-weights}: {@code ConsoleMain} sets the system property {@value #PROPERTY} (forwarded to forked cluster
 * nodes), the launchers export the environment variable {@value #ENV} (inherited by every process they start); the
 * property wins. {@code auto}, the default, is {@code on}: mapped weights were measured as fast as weights read into
 * memory, on the CPU and the GPU, and they load in seconds. {@code off} remains for a platform or file system where mapping misbehaves.
 */
public final class WeightMapping {

	/** The system property carrying {@code --mmap-weights}. */
	public static final String PROPERTY = "juno.mmapWeights";

	/** The environment variable the launchers export for {@code --mmap-weights}. */
	public static final String ENV = "JUNO_MMAP_WEIGHTS";

	/** The accepted values of {@code --mmap-weights}. */
	public enum Mode {
		AUTO, ON, OFF;

		/** The flag spelling. */
		public String flagValue() {
			return name().toLowerCase(Locale.ROOT);
		}
	}

	private WeightMapping() {
	}

	/**
	 * Parses a {@code --mmap-weights} value; {@code null} or blank is {@code auto}.
	 *
	 * @throws IllegalArgumentException naming the flag and the accepted values
	 */
	public static Mode parse(String value) {
		if (value == null || value.isBlank())
			return Mode.AUTO;
		return switch (value.trim().toLowerCase(Locale.ROOT)) {
		case "auto" -> Mode.AUTO;
		case "on" -> Mode.ON;
		case "off" -> Mode.OFF;
		default -> throw new IllegalArgumentException(
				"--mmap-weights " + value + ": expected auto, on or off (system property " + PROPERTY + ")");
		};
	}

	/** The mode this process was started with: {@value #PROPERTY}, else {@value #ENV}, else {@code auto}. */
	public static Mode configured() {
		String value = System.getProperty(PROPERTY);
		return parse(value != null ? value : System.getenv(ENV));
	}

	/** Whether {@code mode} maps the model file: {@code on} and {@code auto} do, {@code off} does not. */
	public static boolean maps(Mode mode) {
		return mode != Mode.OFF;
	}

	/** Whether this process maps model files: {@link #maps(Mode)} of {@link #configured()}. */
	public static boolean enabled() {
		return maps(configured());
	}

	/** One startup line stating how weights are held and, for {@code auto}, what it chose. */
	public static String startupSummary() {
		Mode mode = configured();
		String how = maps(mode) ? "mapped from the model file, read in place" : "read into memory from the model file";
		String chosen = mode == Mode.AUTO ? " (--mmap-weights auto: on)" : " (--mmap-weights " + mode.flagValue() + ")";
		return "weights: " + how + chosen;
	}
}
