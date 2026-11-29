(ch-5-5)=
# 5.5. Embeddings API

`POST /v1/embeddings` is OpenAI wire-compatible and **off by default**: pass `--embeddings` to the
same `local` or `cluster` invocation that starts `--api-port`. A server started without it answers
HTTP 400 (`embeddings_disabled`) on the route rather than ignoring the request.

Juno loads no dedicated embedding models, so embeddings come from the loaded chat model: the
normalized hidden state immediately before the LM head, at every prompt position, reduced to one
vector by the pooling mode:

| Pooling | Behaviour | When to use |
|---|---|---|
| `mean` (default) | Average of the hidden vectors over every prompt position | The default for chat-tuned models |
| `cls` | Hidden vector at the first prompt position | Rarely useful for the decoder models Juno loads |
| `last` | Hidden vector at the final prompt position | Cheapest; tends to under-represent earlier tokens on chat-tuned models; the server logs a one-time warning |

`--pooling` sets the server default; `x_juno_pooling` (`mean` / `cls` / `last`) overrides it for one
request.

```bash
./juno local --model-path /path/to/model.gguf --api-port 8080 --embeddings

curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "What is Java?"}'

# Batch input: one embedding object per string, in request order
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["first sentence", "second sentence"], "x_juno_pooling": "cls"}'
```

The response matches OpenAI's:

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.01, -0.02, ...]}],
  "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
  "usage": {"prompt_tokens": 5, "total_tokens": 5}
}
```

From Java, `JunoPlayer.embed(messages)` returns the same vector in-process
([Chapter 1.3](#ch-1-3)).

## Scope and concurrency

- **Local mode only.** A cluster accepts `--embeddings`, so scripted launches need no per-mode
  branching, but every request answers HTTP 400 (`embeddings_unsupported`): pipeline- and
  tensor-parallel nodes do not extract embeddings.
- **Not scheduled.** Embedding requests run on the HTTP request's own thread, outside the
  scheduler's queue limit and its 429 answer, and outside `--parallel` and `--schedule continuous`.
  Each prompt position runs its own forward pass (no prefill windows), so a long input is
  proportionally slower than a chat prompt of the same length, and a batch input is processed one
  string at a time.
- **Adapters apply.** With `--lora-play`, embeddings reflect the adapter, since they run through
  the same handler chain. Chat completions keep working normally with `--embeddings` on.
- `juno lora` accepts `--embeddings` and prints a warning that it has no effect there.

## See also

- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 1.3 -- Quickstart: JVM Embedding](#ch-1-3)

---

[<- 5.4 OpenAPI Spec](#ch-5-4) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [6.1 On-Prem Cluster ->](#ch-6-1)
