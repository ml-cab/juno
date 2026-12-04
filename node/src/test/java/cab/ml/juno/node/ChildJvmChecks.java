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

import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Arrays;
import java.util.Comparator;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Runs a checks class in this JVM, for a test that starts it as a child JVM: every {@code @Test} method, and every
 * {@code @ParameterizedTest} method once per {@code @CsvSource} row (int, long, float, double, boolean and String
 * parameters). Used for checks that run the 256-bit CPU integer kernels, which must not share a JVM with the 128-bit
 * kernels' allocation checks. Prints {@code checks passed: <n>} and exits 0, or prints the failing check and its
 * stack trace and exits 1.
 */
public final class ChildJvmChecks {

	private ChildJvmChecks() {
	}

	public static void main(String[] args) throws ReflectiveOperationException {
		Class<?> type = Class.forName(args[0]);
		Constructor<?> ctor = type.getDeclaredConstructor();
		ctor.setAccessible(true);
		Object instance = ctor.newInstance();
		Method[] methods = type.getDeclaredMethods();
		Arrays.sort(methods, Comparator.comparing(Method::getName));
		int passed = 0;
		for (Method m : methods) {
			m.setAccessible(true);
			if (m.isAnnotationPresent(Test.class)) {
				run(m, instance, new Object[0], "");
				passed++;
			} else if (m.isAnnotationPresent(ParameterizedTest.class)) {
				for (String row : m.getAnnotation(CsvSource.class).value()) {
					run(m, instance, arguments(m.getParameterTypes(), row), row);
					passed++;
				}
			}
		}
		System.out.println("checks passed: " + passed);
		System.exit(0);
	}

	private static void run(Method m, Object instance, Object[] arguments, String row) throws IllegalAccessException {
		try {
			m.invoke(instance, arguments);
		} catch (InvocationTargetException e) {
			System.out.println("FAILED " + m.getName() + (row.isEmpty() ? "" : " [" + row + "]"));
			e.getCause().printStackTrace(System.out);
			System.exit(1);
		}
	}

	private static Object[] arguments(Class<?>[] types, String row) {
		String[] cells = row.split(",");
		if (cells.length != types.length)
			throw new IllegalArgumentException("row '" + row + "' has " + cells.length + " values for " + types.length
					+ " parameters");
		Object[] values = new Object[types.length];
		for (int i = 0; i < types.length; i++) {
			String c = cells[i].trim();
			Class<?> t = types[i];
			values[i] = t == int.class ? Integer.parseInt(c)
					: t == long.class ? Long.parseLong(c)
					: t == float.class ? Float.parseFloat(c)
					: t == double.class ? Double.parseDouble(c)
					: t == boolean.class ? Boolean.parseBoolean(c)
					: t == String.class ? c : fail(t);
		}
		return values;
	}

	private static Object fail(Class<?> t) {
		throw new IllegalArgumentException("unsupported parameter type " + t.getName());
	}
}
