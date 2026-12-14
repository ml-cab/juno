(ch-5-6)=
# 5.6. Rerank API

`POST /v1/rerank` scores documents against a query with a **reranker**: a model that reads the query and one
document together and returns how relevant the document is. Retrieval with embeddings finds candidates fast;
a reranker orders the best of them more precisely. There is no OpenAI equivalent; the request and response follow
the common rerank shape.

## Rerankers

| Model | Store id | Languages | Context (per query/document pair) | Heap |
|---|---|---|---|---|
| bge-reranker-base | `bge-reranker-base` | English, Chinese | 512 tokens | 2g |
| bge-reranker-v2-m3 | `bge-reranker-v2-m3` | multilingual | 8192 tokens | 3g |
| jina-reranker-v2-base-multilingual | `jina-reranker-v2-base-multilingual` | multilingual | 1024 tokens | 2g |
| Qwen3-Reranker 0.6B | `qwen3-reranker-0.6b` | multilingual | 40960 tokens | 3g |

The four are in Juno's model store with pinned files ([Chapter 3.11](#ch-3-11)). A file is a reranker of one of
two kinds:

- an **encoder** (cross-encoder): a `bert` encoder with a classification head (`cls.output.weight`) and a
  SentencePiece-Unigram vocabulary (`tokenizer.ggml.model = t5`, the XLM-RoBERTa family);
- a **decoder**: a `qwen3` model whose file declares rank pooling (`pooling_type` 4), a head of two rows labelled
  `yes` and `no`, and its own prompt template (`tokenizer.chat_template.rerank`). Juno fills the template with the
  query and the document, reads it causally, and scores the last token.

Other reranker files are refused at load, naming what is missing; a decoder reranker is never loaded as a chat
model.

```bash
./juno local --model-path ~/.cache/juno/models/bge-reranker-base-Q8_0.gguf --api-port 8080
```

```
  - Reranker bge-reranker-base (bert): context 512 tokens per query/document pair, CPU. Reranking is on: POST http://localhost:8080/v1/rerank
```

The console then ranks what you type as `query || document || document ...`:

```
rerank> what is panda? || hi || The giant panda is a bear species endemic to China.
ranked>
  1. [1]   2.4807  The giant panda is a bear species endemic to China.
  2. [0]  -8.1516  hi
```

## Request and response

```bash
curl -s http://localhost:8080/v1/rerank -H 'Content-Type: application/json' -d '{
  "query": "What is a panda?",
  "documents": ["hi", {"text": "The giant panda is a bear species endemic to China."}],
  "top_n": 1,
  "return_documents": true
}'
```

```json
{"object": "list", "model": "bge-reranker-base",
 "results": [{"index": 1, "relevance_score": 2.4807, "document": {"text": "The giant panda is a bear species endemic to China."}}],
 "usage": {"prompt_tokens": 31, "total_tokens": 31}}
```

| Field | Meaning |
|---|---|
| `query` | Required, non-blank |
| `documents` | Required, at least one; each a non-blank string or `{"text": string}` |
| `top_n` | How many results to return, at least 1 (default: all) |
| `return_documents` | Include each result's text (default false) |
| `model` | Optional; the server answers with the model it serves and logs a different name once |

Results come **highest score first**; equal scores keep request order. `index` is the document's position in the
request. `relevance_score` is the model's **raw logit**: higher is more relevant, it is not a probability, and
its range differs between models, so compare scores within one model only. For a decoder reranker it is the
log-odds of "yes" (the model's yes logit minus its no logit); the probability of "yes" is its sigmoid,
`1 / (1 + exp(-score))`. `usage` counts the tokens of every
query/document pair, special tokens included.

How a reranker is served:

- **One pass per pair.** An encoder reads each query/document pair whole, with bidirectional attention; the
  documents of one request are scored together, and each gets exactly the score it would get alone. A decoder
  reads each pair causally, one pair after another. Scores match a float64 reference implementation of the same
  file: encoders to float rounding; the decoder within 2% of its score range on the default 8-bit CPU kernels
  (scores come out slightly larger in magnitude; the order of documents is the reference's).
- **No truncation.** A pair longer than the model's context answers HTTP 400 `context_length_exceeded`, naming
  the document, its token count and the limit. Shorten or split the document yourself.
- **Embedding fields are refused.** `dimensions`, `x_juno_pooling`, `x_juno_normalize` and `encoding_format`
  answer HTTP 400 naming the field: a reranker returns one score per document, not a vector.
- **Text generation and embeddings are refused.** On this server `POST /v1/chat/completions` and
  `POST /v1/embeddings` answer HTTP 400 `model_is_rerank_only`, and `POST /v1/inference` (and `/stream`) HTTP
  400 `MODEL_IS_RERANK_ONLY`, each naming the model. Every other server answers `POST /v1/rerank` with HTTP 400
  `model_is_not_reranker`. `./juno cluster`, `./juno lora`, `--lora-play`, `--mmproj-path`,
  `--schedule continuous`, `--prefill-batch` and `./juno merge` refuse the file at startup in one `ERROR:` line
  with exit status 1. `--gpu-layers`, `--parallel` and `--pooling` print a notice and do not apply.
- **CPU only** in this release. The weights are held in float (four bytes each); the store's `heap` gives a
  heap that serves each model.
- `./juno test --model-path <reranker>` runs five checks: the file loads as a reranker, an answer ranks above an
  unrelated text, an over-context pair is refused, generation and embeddings are refused, and the REST server
  answers.

## From Java

```java
try (JunoPlayer player = JunoPlayer.builder(Path.of("bge-reranker-base-Q8_0.gguf")).build()) {
    List<RerankModel.Ranked> ranked = player.rerank("What is a panda?", List.of("hi",
            "The giant panda is a bear species endemic to China."));
    ranked.get(0).index();   // 1
    ranked.get(0).score();   // the raw logit
}
```

`chat()`, `embed()` and the other generation methods throw `UnsupportedOperationException` naming the model;
`startRerankApiServer(port)` starts the REST server. `rerank` on a chat or embedding model throws the same way.

## Scope and concurrency

- **Local mode only.** Cluster mode refuses a reranker at startup.
- **Not scheduled.** Rerank requests run on the HTTP request's own thread, outside the scheduler's queue limit and
  its 429 answer, and outside `--parallel` and `--schedule continuous`.

## See also

- [Chapter 5.5 -- Embeddings API](#ch-5-5)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 3.11 -- Model Store](#ch-3-11)

---

[<- 5.5 Embeddings API](#ch-5-5) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [6.1 On-Prem Cluster ->](#ch-6-1)
