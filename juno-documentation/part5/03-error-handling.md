(ch-5-3)=
# 5.3. Error Handling

Error responses from the OpenAI-compatible API follow the OpenAI error envelope:

```json
{"error": {"message": "...", "type": "...", "code": "..."}}
```

| HTTP | `code` | Cause |
|------|--------|-------|
| 400 | `invalid_request` | Missing or empty messages, `n` greater than 1, or an invalid body |
| 400 | `invalid_request` | A request Juno cannot honour exactly: a JSON Schema keyword outside the supported subset; `tools` on a chat template that cannot express them; `tools` combined with `response_format` JSON modes, `x_juno_grammar` or `--grammar-file`; `x_juno_grammar` combined with `response_format` JSON modes; `min_tokens` above the maximum; `x_juno_loras` (`param` named) of another shape, naming an adapter the server does not serve, or on a server without `--lora-serve`; `x_juno_context_shift` where shifting cannot work (a cluster, `draft-simple`, a system prompt filling half the context) |
| 400 | `embeddings_disabled` / `embeddings_unsupported` | `/v1/embeddings` on a server started without `--embeddings` / on a pipeline that cannot extract embeddings (a cluster) |
| 400 | `context_length_exceeded` | `/v1/embeddings`: an input longer than the embedding model's context, naming its token count and the limit (never truncated) |
| 400 | `invalid_request` (`param: dimensions`) | `/v1/embeddings`: `dimensions` the model does not publish, on a model that publishes none, or with `x_juno_normalize: false` |
| 400 | `model_is_embedding_only` | `/v1/chat/completions` on a server of a dedicated embedding model; `/v1/inference` and `/v1/inference/stream` answer `MODEL_IS_EMBEDDING_ONLY` in the native error shape |
| 400 | `model_is_rerank_only` | `/v1/chat/completions` or `/v1/embeddings` on a server of a reranker; `/v1/inference` and `/v1/inference/stream` answer `MODEL_IS_RERANK_ONLY` in the native error shape |
| 400 | `model_is_not_reranker` | `/v1/rerank` on a server whose model is not a reranker |
| 400 | `context_length_exceeded` | `/v1/rerank`: a query/document pair longer than the reranker's context, naming the document, its token count and the limit (never truncated) |
| 400 | `invalid_request` (`param` named) | `/v1/rerank`: a blank `query`, no or blank `documents`, `top_n` below 1, or an embedding field (`dimensions`, `x_juno_pooling`, `x_juno_normalize`, `encoding_format`) |
| 409 | `session_busy` | A chat request for a session that is being saved, restored or deleted |
| 503 | `service_unavailable` | No model loaded or model not ready |
| 429 | `rate_limit_exceeded` | Scheduler queue full; `Retry-After` header is set |
| 500 | `internal_error` | Unexpected inference error |

## When a streaming client disconnects

Closing the connection of a streaming request (`/v1/chat/completions` with `stream: true`, `/v1/inference/stream`,
the streaming `/v1/vision/chat`) ends its generation. The server notices when it next writes to the closed connection,
usually within a token or two; other requests in the same batch continue. With `n` above 1, all choices end together. A
session keeps its prompt, so the conversation can continue.

A request that writes nothing while it works is not noticed and runs to its end: a blocking request, and a streaming
request with `tools`, whose reply is sent once it is complete. A prompt being processed is finished first.

## Session endpoints

`/v1/sessions/{id}/save`, `/restore` and `DELETE /v1/sessions/{id}` answer errors in the native
shape, `{"code": 400, "error": "BAD_REQUEST", "message": "..."}`:

| HTTP | `error` | Cause |
|------|---------|-------|
| 400 | `BAD_REQUEST` | No `--session-dir`; a bad id; a saved file of other KV (model, adapters, cache types, layer split) or a damaged one; a session that may not be saved (one holding an image) |
| 404 | `NOT_FOUND` | Nothing saved under the id, or a save of a session holding no KV |
| 409 | `CONFLICT` | A request of that session is in flight |

## See also

- [Chapter 5.1 -- Juno Native API](#ch-5-1)
- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)

---

[<- 5.2 OpenAI-Compatible API](#ch-5-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [5.4 OpenAPI Spec ->](#ch-5-4)