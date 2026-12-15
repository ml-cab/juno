(ch-5-5)=
# 5.5. Embeddings API

`POST /v1/embeddings` is OpenAI wire-compatible. It serves two kinds of model:

- a **dedicated embedding model** (a text encoder: `bert`, `nomic-bert`), served as soon as `./juno local`
  starts, with no flag;
- a **chat model**, when the server is started with `--embeddings` (otherwise the route answers HTTP 400
  `embeddings_disabled` rather than ignoring the request).

Every vector is returned at **unit length** (L2) unless the request sets `x_juno_normalize: false`.

## Dedicated embedding models

| Model | Store id | `general.architecture` | Dimensions | Context | Pooling (from the file) |
|---|---|---|---|---|---|
| nomic-embed-text v1.5 | `nomic-embed-text-v1.5` | `nomic-bert` | 768 | 2048 tokens | mean |
| bge-small-en v1.5 | `bge-small-en-v1.5` | `bert` | 384 | 512 tokens | cls |
| all-MiniLM-L6-v2 | `all-minilm-l6-v2` | `bert` | 384 | 512 tokens | mean |

The three are in Juno's model store with pinned files ([Chapter 3.11](#ch-3-11)). Other files that declare
`bert` or `nomic-bert` load too; other encoder families (`jina-bert-v2`, `nomic-bert-moe`, ...) are refused at
load by name.

```bash
./juno local --model-path ~/.cache/juno/models/nomic-embed-text-v1.5.Q8_0.gguf --api-port 8080
```

```
  - Embedding model nomic-embed-text-v1.5 (nomic-bert): 768 dimensions, context 2048 tokens, pooling mean, CPU. Embeddings are on: POST http://localhost:8080/v1/embeddings
```

The console then embeds what you type: each line prints its token count, its dimensions and the first
values of its unit-length vector. Type `exit` to leave; with `--api-port` the server keeps running.

How an embedding model is served:

- **One pass over the whole input.** The encoder reads every token at once with bidirectional attention: no
  KV cache, no sampling. The inputs of one request are encoded together, and each gets exactly the vector it
  would get alone.
- **The model's own pooling.** The file declares mean or CLS pooling and that is the default;
  `x_juno_pooling` overrides it per request. `--pooling` does not change it (the server prints a notice).
- **No truncation.** An input longer than the model's context (`[CLS]` and `[SEP]` included) answers HTTP
  400 `context_length_exceeded`, naming its token count and the limit. Split long texts yourself.
- **No prefixes added.** Some models expect a task prefix: nomic-embed-text `search_query: ` before a query
  and `search_document: ` before a document; bge-small a query instruction
  (`Represent this sentence for searching relevant passages: `), none before a passage. Juno sends the text
  as given; the model store lists each model's prefixes (`query_prefix`, `document_prefix`).
- **Text generation is refused.** On this server `POST /v1/chat/completions` answers HTTP 400
  `model_is_embedding_only` and `POST /v1/inference` (and `/stream`) HTTP 400 `MODEL_IS_EMBEDDING_ONLY`, each
  naming the model. `./juno cluster`, `./juno lora`, `--lora-play`, `--mmproj-path`, `--schedule continuous`,
  `--prefill-batch` and `./juno merge` refuse the file at startup in one `ERROR:` line with exit status 1.
  `--gpu-layers` and `--parallel` print a notice and do not apply.
- **CPU only** in this release. Encoders hold their weights in float (four bytes each) and multiply in float,
  so a vector matches an exact float64 computation of the same file (cosine 1.000000 on the store's models)
  whatever `-Djuno.cpu.integerKernels` says; each store entry's `heap` serves the model.

### `dimensions`

A model trained for truncation publishes the sizes it may be cut to; nomic-embed-text v1.5 publishes 768,
512, 256, 128 and 64. With `dimensions`, Juno applies the model's recipe: layer-normalize the full vector,
keep the first `dimensions` values, return them at unit length.

```bash
curl http://localhost:8080/v1/embeddings -H "Content-Type: application/json" \
  -d '{"input": "search_query: what is Java?", "dimensions": 256}'
```

Any other size, `dimensions` on a model that publishes none (every chat model, bge-small, all-MiniLM), and
`dimensions` together with `x_juno_normalize: false` answer HTTP 400 with `param: dimensions`.

## Chat models

With `--embeddings`, a chat model's embeddings are its normalized hidden state immediately before the LM
head, at every prompt position, reduced to one vector by the pooling mode:

| Pooling | Behaviour | When to use |
|---|---|---|
| `mean` (default) | Average of the hidden vectors over every prompt position | The default for chat-tuned models |
| `cls` | Hidden vector at the first prompt position | Rarely useful for decoder models |
| `last` | Hidden vector at the final prompt position | Cheapest; tends to under-represent earlier tokens on chat-tuned models; the server logs a one-time warning |

`--pooling` sets the server default; `x_juno_pooling` (`mean` / `cls` / `last`) overrides it for one
request. A dedicated embedding model gives better vectors for search and clustering.

```bash
./juno local --model-path /path/to/model.gguf --api-port 8080 --embeddings

curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["first sentence", "second sentence"], "x_juno_pooling": "cls"}'
```

**Changed in 0.1.3:** chat-model vectors are unit length by default, as every model's are. Earlier releases
returned the raw pooled vector; send `"x_juno_normalize": false` to keep that.

## Request and response

| Field | Meaning |
|---|---|
| `input` | A string or an array of strings; blank strings and empty arrays answer 400 |
| `model` | Optional; the served model answers |
| `encoding_format` | `float` only |
| `x_juno_pooling` | `mean`, `cls` or `last`; overrides the default pooling |
| `x_juno_normalize` | `true` (default): unit-length vectors; `false`: the raw pooled vector |
| `dimensions` | Truncate to a size the model publishes (see above) |

The response matches OpenAI's:

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.01, -0.02, ...]}],
  "model": "nomic-embed-text-v1.5",
  "usage": {"prompt_tokens": 9, "total_tokens": 9}
}
```

From Java, `JunoPlayer.embed(String)` returns the unit-length vector of a text, for an embedding model and a
chat model alike; on an embedding model `chat()` and the other generation methods throw, naming the model
([Chapter 1.3](#ch-1-3)). `JunoPlayer.embed(messages)` (a chat prompt's last-token state) is unchanged.

## GELU form (`--encoderGelu`)

The BERT encoders (the `bert` embedding models and rerankers) compute their feed-forward activation with the tanh
approximation of GELU by default. `--encoderGelu exact` computes the exact GELU, the activation the models were
trained with; the startup line then says so. Vectors and scores move slightly between the two (on bge-reranker-base
up to 0.4% of the score range); other encoders and every chat model are unaffected ([Chapter 3.2](#ch-3-2)).

## Scope and concurrency

- **Local mode only.** A cluster accepts `--embeddings` for a chat model, so scripted launches need no
  per-mode branching, but every request answers HTTP 400 (`embeddings_unsupported`): pipeline- and
  tensor-parallel nodes do not extract embeddings. An embedding model is refused by cluster mode at startup.
- **Not scheduled.** Embedding requests run on the HTTP request's own thread, outside the scheduler's queue
  limit and its 429 answer, and outside `--parallel` and `--schedule continuous`. For a chat model each
  prompt position runs its own forward pass (no prefill windows), and a batch input is processed one string
  at a time.
- **Adapters apply** to a chat model: with `--lora-play`, embeddings reflect the adapter. Chat completions
  keep working normally with `--embeddings` on.
- `juno lora` accepts `--embeddings` and prints a warning that it has no effect there.

## See also

- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 3.11 -- Model Store](#ch-3-11)
- [Chapter 1.3 -- Quickstart: JVM Embedding](#ch-1-3)
- [Chapter 5.6 -- Rerank API](#ch-5-6)

---

[<- 5.4 OpenAPI Spec](#ch-5-4) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [5.6 Rerank API ->](#ch-5-6)
