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

import java.io.IOException;
import java.io.PrintWriter;

import io.javalin.http.Context;

/**
 * Writes server-sent events to one client and notices when that client has gone. A servlet's {@link PrintWriter} never
 * throws: a closed connection shows only in {@link PrintWriter#checkError()}, on a write after the one that met it.
 */
public final class SseWriter implements SseTokenConsumer.SseEmitter {

	private final PrintWriter out;
	private volatile boolean disconnected;

	SseWriter(PrintWriter out) {
		this.out = out;
	}

	/** Turns the response of {@code ctx} into an event stream. */
	public static SseWriter open(Context ctx) throws IOException {
		ctx.res().setContentType("text/event-stream");
		ctx.res().setCharacterEncoding("UTF-8");
		ctx.res().setHeader("Cache-Control", "no-cache");
		ctx.res().setHeader("X-Accel-Buffering", "no");
		return new SseWriter(ctx.res().getWriter());
	}

	/** Sends one event at once; does nothing once the client has gone. */
	@Override
	public void emit(String data) {
		if (disconnected)
			return;
		out.write("data: " + data + "\n\n");
		disconnected = out.checkError(); // flushes first
	}

	/** Whether a write has failed because the client closed its connection. */
	@Override
	public boolean disconnected() {
		return disconnected;
	}
}
