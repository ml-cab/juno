(ch-13-4)=
# 13.4. Sessions

A session is a conversation identified by `x_juno_session_id` on chat completions (1 to 128
letters, digits, `-`, `_` or `.`). Juno keeps the session's KV in memory between turns, so each
turn prefills only what is new. The client still sends the whole conversation every turn, as with
any OpenAI-compatible server; Juno recognises the part it has already computed.

The session's KV stays in memory until `DELETE /v1/sessions/{id}`. A turn that context-shifted
([Chapter 13.3](#ch-13-3)) does not offer its KV to the next turn.

## Saving and restoring (`--session-dir`)

Three endpoints manage a session's KV explicitly. The client never sends a path or file name.

| Endpoint | What it does |
|---|---|
| `POST /v1/sessions/{id}/save` | Writes the session's KV under `--session-dir`: one file per stage holding its layers' rows exactly as stored (halves for `f16`, floats for `f32`, blocks for `q8_0`/`q4_0`), then a manifest `{id}.session`. A save replaces an earlier one |
| `POST /v1/sessions/{id}/restore` | Replaces the session's KV with the saved one, in this process or a later one. The next turn sends the conversation as usual; only the new turn is prefilled, and its reply is the one the uninterrupted session gives |
| `DELETE /v1/sessions/{id}` | Frees the session's KV in memory on every stage, cluster nodes included. Saved files stay; needs no session directory |

Each answers `{"session_id", "tokens", "bytes", "elapsed_ms"}`.

```bash
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8080 --session-dir ~/juno-sessions
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama","x_juno_session_id":"chat-1","messages":[{"role":"user","content":"Name three colors."}]}'
curl -s -X POST localhost:8080/v1/sessions/chat-1/save
# ... restart the server with the same --session-dir ...
curl -s -X POST localhost:8080/v1/sessions/chat-1/restore
# the next turn sends the conversation so far plus the new message, with the same x_juno_session_id
curl -s -X DELETE localhost:8080/v1/sessions/chat-1     # free its memory when the conversation ends
```

**What a restore checks** before it changes anything, refusing with HTTP 400 naming the
difference: the model file (name, size and a SHA-256 of its first MiB), the `--lora-play` adapters,
the K and V cache types, and the file format. Each stage then checks its own file: its layer range
(and rank on a tensor-parallel node), KV width, the tokens, and a checksum over the whole file; a
stage that refuses leaves the session with no KV. Files are written under a temporary name and
renamed into place, so a reader never sees half a file. Rows are stored by position, so a session
saved under `static` restores under `continuous` and the other way round.

**Status codes.** 400 without `--session-dir`, for a bad id, for a file of other KV or a damaged
one, and for a session that may not be saved (one whose KV holds an image); 404 when nothing is
saved under the id, or for a save of a session holding no KV; 409 when a request of the session is
in flight. A chat request for a session that is being saved, restored or deleted answers 409 too,
so the KV never changes under a save.

**In a cluster** each node writes its own layers under its own session directory (the launcher
passes it to the forked nodes; a standalone node reads `JUNO_SESSION_DIR`) and the coordinator
writes the manifest. A restore needs the same layer split and each node's files: on the same
hosts, or with the session directory on shared storage. A different split answers 400 naming the
stages the session was saved on.

Saves and restores are never automatic: nothing is written to disk unless a client asks, and only
these calls touch the disk. The interactive prompt has no save command.

## From Java

- `JunoPlayer.builder(model).sessionDir(dir)`, then `player.sessions().save(id)`, `.restore(id)`,
  `.delete(id)`.
- `JunoHttpClient.withSession(id)` sends `x_juno_session_id`; `saveSession(id)`,
  `restoreSession(id)` and `deleteSession(id)` call the endpoints.

## See also

- [Chapter 13.2 -- KV Cache](#ch-13-2)
- [Chapter 5.1 -- Juno Native API](#ch-5-1)
- [Chapter 5.3 -- Error Handling](#ch-5-3)

---

[<- 13.3 Context Length](#ch-13-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.5 Structured Output and Tools ->](#ch-13-5)
