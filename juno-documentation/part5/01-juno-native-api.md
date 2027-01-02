(ch-5-1)=
# 5.1. Juno Native API

`InferenceApiServer` (Javalin) is the single HTTP entry point on the coordinator. It exposes the
Juno-native surface below alongside the [OpenAI-compatible API](#ch-5-2). Both
surfaces share the same underlying `RequestScheduler` and `GenerationLoop`, so behavior and
performance are identical regardless of which surface a client uses.

## Native inference endpoints

| Method | Path | Handler |
|--------|------|---------|
| `POST` | `/v1/inference` | `handleBlockingInference`: blocking, returns `GenerationResult`. Response includes `x_juno_ai_disclosure` (EU AI Act Article 50 transparency notice, see [Chapter 9.7](#ch-9-7)) |
| `POST` | `/v1/inference/stream` | `handleStreamingInference`: SSE, one event per token |
| `GET` | `/v1/models` | `OpenAiChatHandler.handleListModels` |
| `GET` | `/v1/models/{modelId}` | `OpenAiChatHandler.handleGetModel` |
| `DELETE` | `/v1/models/{modelId}` | `handleUnloadModel` |
| `GET` | `/v1/cluster/health` | `handleClusterHealth`: per-node health rollup, plus the KV counters below |

`POST /v1/inference` and `/v1/inference/stream` take `contextShift: true|false` to override
`--context-shift` for one request ([Chapter 13.3](#ch-13-3)). They take `loras: [{"name", "scale"}]` to run with
adapters the server loads with `--lora-serve` ([Chapter 4.4](#ch-4-4)); an unknown name answers
400 `BAD_REQUEST`. Each SSE event of
`/v1/inference/stream` is a JSON object `{"token":"...","isComplete":false}` until the terminal
event; control characters in a token are escaped, so every event is one valid `data:` line. A piece of a
reply's reasoning (the text between `<think>` and `</think>`, see [Chapter 5.2](#ch-5-2)) arrives in an event
marked `"reasoning":true`; the blocking reply carries that text in `reasoning`, apart from `text`, and only
when the reply reasoned.

## Sessions

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/sessions/{id}/save` | Write the session's KV under `--session-dir` |
| `POST` | `/v1/sessions/{id}/restore` | Replace the session's KV with the saved one |
| `DELETE` | `/v1/sessions/{id}` | Free the session's KV in memory on every stage |

Each answers `{"session_id", "tokens", "bytes", "elapsed_ms"}`. See [Sessions](#ch-13-4) for the
rules and status codes.

## Model store

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/v1/store/models` | Juno's supported models and their state in the model directory |
| `GET` | `/v1/store/models/{id}` | One model |
| `POST` | `/v1/store/models/{id}/download` | Fetch and verify it in the background (202; 200 when already verified) |
| `DELETE` | `/v1/store/models/{id}` | Delete its file (409 while it downloads) |

See [Model Store](#ch-3-11) for the states and the directory.

## LoRA training

Served by `./juno lora --api-port N` only, on the training REPL's own server (the local and
cluster inference servers do not have these paths):

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/lora/train-file-qa` | Train the adapter on a JSON array of `{"Q","A"}` pairs; answers `pairCount`, `unitCount`, `finalTrainLoss`, `passCount`, `optimizerUpdateCount`, `stopReason`, `targetReached`, and with `--profile-model` the dataset report's counts in `datasetReport` |
| `POST` | `/v1/lora/save` | Write the adapter checkpoint; answers `saved`, `path`, and with `--profile-model` the adapter profile's `profile` path |

Errors answer `{"code", "error", "message"}`: 400 `BAD_REQUEST` for a body that is not a
non-empty array of pairs with non-blank string `Q` and `A` (the message names the index and the
field), 500 `INTERNAL` when training or the write fails. See [Chapter 4.3](#ch-4-3).

## Embeddings

`POST /v1/embeddings` (OpenAI-compatible, enabled with `--embeddings`); see
[Chapter 5.5](#ch-5-5).

## Cluster health counters

Besides the per-node rollup, `/v1/cluster/health` reports:

| Field | Meaning |
|---|---|
| `sharedPrefixHits`, `sharedPrefixTokens` | Requests that started from a kept prompt, and the positions they skipped |
| `sharedPrefixHeldTokens`, `sharedPrefixBudget` | Positions kept now, and the budget (`--prefix-cache-tokens`) |
| `kvPagesLive`, `kvPagesIdle`, `kvPagesReclaimed`, `kvPageBytes` | Paged KV under `continuous`: pages in use, idle pages, pages returned to the heap since startup, heap held by live and idle pages (all `0` under `static`) |

## Health and console

| Method | Path | Handler |
|--------|------|---------|
| `GET` | `/` | `handleConsole`: embedded coordinator web console |
| `GET` | `/health-ui` | `handleHealthDashboard`: node health dashboard HTML |
| `POST` | `/health/probe` | `handleHealthProbeProxy`: proxies probe to `HealthReporter` |
| `GET` | `/health-data` | `handleHealthDataProxy`: proxies health JSON from nodes |

`/v1/inference/stream` does not currently include the disclosure field; see
[Chapter 9.7](#ch-9-7) for the residual-scope note.

## See also

- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 5.4 -- OpenAPI Spec](#ch-5-4)

---

[<- 4.8 Testing Checklist](#ch-4-8) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [5.2 OpenAI-Compatible API ->](#ch-5-2)