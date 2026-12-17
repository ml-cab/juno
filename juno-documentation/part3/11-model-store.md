(ch-3-11)=
# 3.11. Model Store

Juno keeps a short list of supported models, each pinned so every machine runs on byte-identical
weights, and fetches and verifies them for you: from Java (`cab.ml.juno.player.models`) or over
REST (`/v1/store/models`). The hardware validation kit and the cookbook use the same code, the same
model directory and the same `verified.json`, so a model one of them downloaded serves the others.
`--hf` ([Chapter 3.9](#ch-3-9)) stays the way to fetch any other GGUF from the Hugging Face Hub.

## Supported models

A supported model is one file in a model repository (the default repository, `HF`, is the Hugging
Face Hub at `https://huggingface.co`), pinned to a commit, a size and a SHA-256, and fetched from
`<url>/<repo>/resolve/<commit>/<file>`. Juno's own list, `models.json` in `juno-player`:

| Id | Model | Size |
|---|---|---|
| `tinyllama-1.1b` (default) | TinyLlama 1.1B Chat Q4_K_M, `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | 637 MiB |
| `moondream2` | moondream2 Q5_K, the vision model, `moondream2-q5_k.llamafile` ([Part 12](#ch-12-1)) | 1.8 GiB |
| `nomic-embed-text-v1.5` | nomic-embed-text v1.5 Q8_0, embedding model, `nomic-embed-text-v1.5.Q8_0.gguf` ([Chapter 5.5](#ch-5-5)) | 139 MiB |
| `bge-small-en-v1.5` | bge-small-en v1.5 Q8_0, embedding model, `bge-small-en-v1.5-q8_0.gguf` | 35 MiB |
| `all-minilm-l6-v2` | all-MiniLM-L6-v2 Q8_0, embedding model, `all-MiniLM-L6-v2-Q8_0.gguf` | 24 MiB |
| `bge-reranker-base` | bge-reranker-base Q8_0, reranker, `bge-reranker-base-Q8_0.gguf` ([Chapter 5.6](#ch-5-6)) | 290 MiB |
| `bge-reranker-v2-m3` | bge-reranker-v2-m3 Q8_0, multilingual reranker, `bge-reranker-v2-m3-Q8_0.gguf` | 606 MiB |
| `jina-reranker-v2-base-multilingual` | jina-reranker-v2-base-multilingual Q8_0, multilingual reranker, `jina-reranker-v2-base-multilingual-Q8_0.gguf` | 291 MiB |
| `qwen3-reranker-0.6b` | Qwen3-Reranker 0.6B Q8_0, multilingual decoder reranker, `qwen3-reranker-0.6b-q8_0.gguf` | 610 MiB |
| `gte-multilingual-reranker-base` | gte-multilingual-reranker-base Q8_0, multilingual reranker, `gte-multilingual-reranker-base-Q8_0.gguf` (its rotary metadata corrected at load, `--ggufRopeFix`, [Chapter 5.6](#ch-5-6)) | 317 MiB |
| `gte-reranker-modernbert-base` | gte-reranker-modernbert-base Q8_0, English reranker (ModernBERT), `gte-reranker-modernbert-base-Q8_0.gguf` | 153 MiB |
| `jina-reranker-v1-tiny-en` | jina-reranker-v1-tiny-en F16, English reranker, `ggml-model-f16.gguf` and the published `model.safetensors` saved as `ggml-model-f16.safetensors` | 64 + 63 MiB |
| `jina-reranker-v1-turbo-en` | jina-reranker-v1-turbo-en F16, English reranker, `Jina-Bert-Implementation-38M-F16.gguf` and its published weights as `Jina-Bert-Implementation-38M-F16.safetensors` | 73 + 72 MiB |
| `ms-marco-minilm-l6-v2` | ms-marco-MiniLM-L6-v2 Q8_0, English reranker, `ms-marco-MiniLM-L6-v2-Q8_0.gguf` and its published weights as `ms-marco-MiniLM-L6-v2-Q8_0.safetensors` | 24 + 87 MiB |
| `ms-marco-minilm-l12-v2` | ms-marco-MiniLM-L12-v2 Q8_0, English reranker, `ms-marco-MiniLM-L12-v2.Q8_0.gguf` and its published weights as `ms-marco-MiniLM-L12-v2.Q8_0.safetensors` | 35 + 127 MiB |

An entry may name a `companion`: a second pinned file the model needs beside its GGUF (repository, commit, file, size,
SHA-256). The store downloads, verifies and deletes it with the model and saves it as `<GGUF name without
.gguf>.safetensors`; `/v1/store/models` lists it under `companion` (`file`, `bytes`, `sha256`), and the model is
`verified` only when both files are. The jina-reranker-v1 and ms-marco-MiniLM entries use one for the pooler their GGUF lacks
([Chapter 5.6](#ch-5-6)).

Every entry has a `capability`: `chat` (the default when a list names none), `vision`, `embedding` or
`rerank` (a cross-encoder, served on `/v1/rerank`). An
embedding entry also lists its `pooling` (`mean` or `cls`), the sizes `dimensions` accepts on
`/v1/embeddings` (nomic-embed-text: 768, 512, 256, 128, 64; the others none), and the prefixes the model
expects, which Juno does not add: nomic-embed-text `search_query: ` / `search_document: `, bge-small a query
instruction `Represent this sentence for searching relevant passages: `. `GET /v1/store/models` shows them
(`capability`, `pooling`, `dimensions`, `query_prefix`, `document_prefix`).

Two more lists use the same format and directory, in the `juno-test-kit` repository:

| List | Content |
|---|---|
| The kit's `models.json` | The models the kit's probes run on: the five above plus Qwen2.5-3B, Phi-3.5-mini, Mistral 7B and Qwen3-1.7B ([Chapter 8.3](#ch-8-3)) |
| `assets/complete-models.json` | Every model a kit run ever passed on, with each host and backend (CPU or GPU) it passed on: the record of what Juno has been tested on |

A list is refused when it names a model or repository twice, a model names a repository that is not
listed, a SHA-256 is not 64 hexadecimal digits, or the default model or repository is not listed.

## The model directory

Models are kept in `~/.cache/juno/models`. `-Djuno.models.dir=<dir>`, else the environment
variable `JUNO_MODELS_DIR`, names another directory; the setting moves `--hf` downloads too, which
go to `<dir>/<org>_<repo>/`. The directory's `verified.json` lists every supported model with its
SHA-256 and download URL, and every file hashed so far by path, size and modification time: a file
is hashed once, and hashed again only after it changed. Tools merge into the file, so a model one
list names stays when another writes.

## Java API

```java
ModelStore store = ModelStore.open();                          // Juno's list, the model directory
Path tiny = store.ensureDefault(System.out);                   // verified, downloaded when missing
Path vision = store.ensure(store.catalog().byId("moondream2"), System.out);
```

| Method | Description |
|---|---|
| `ModelStore.open()` / `open(catalog)` | Juno's list, or another, in `defaultDir()`, downloading over HTTPS |
| `ModelStore.defaultDir()` | `-Djuno.models.dir`, else `JUNO_MODELS_DIR`, else `~/.cache/juno/models` |
| `present(model)` | The file when its name and size match, else `null`; hashes and writes nothing |
| `verified(model)` | Whether the present file is recorded with the list's SHA-256; hashes nothing |
| `ensure(model, out)` | The file when its SHA-256 matches; otherwise downloads it and checks the download, which is deleted and reported as an `IOException` when its hash differs. A progress line goes to `out` every five seconds |
| `ensureDefault(out)` | `ensure` for the list's default model |
| `remove(model)` | Deletes the model's file and its recorded hash |
| `ModelCatalog.bundled()` | Juno's list: `models()`, `byId(id)`, `defaultModelEntry()`, `checkout(model)`; `ModelCatalog.read(path)` reads another `models.json` |

## REST

Every API server (`./juno local --api-port`, `./juno cluster --api-port`, the coordinator, and
`JunoPlayer.startApiServer`) serves Juno's list. There is no OpenAI equivalent; the routes are in
both API specifications ([Chapter 5.4](#ch-5-4)). In a cluster the files are on the coordinator's
machine. The store fetches and deletes files; it does not load a model into the running server.

| Endpoint | Answer |
|---|---|
| `GET /v1/store/models` | Every model with its state, the directory and the default model |
| `GET /v1/store/models/{id}` | One model |
| `POST /v1/store/models/{id}/download` | 200 when the model is already verified; otherwise 202 and a verified download in the background (one at a time, in the order asked) |
| `DELETE /v1/store/models/{id}` | Deletes the file; 409 while the model downloads |

A model's `state` is `absent`, `present` (the right name and size, not hashed yet), `verified`,
`downloading` (with `received` bytes) or `failed` (with `error`, for example a download whose
SHA-256 differs). An id outside the list answers 404.

```bash
curl -X POST http://localhost:8080/v1/store/models/moondream2/download
curl http://localhost:8080/v1/store/models/moondream2     # "state": "downloading", then "verified"
```

## Who uses it

- The kit ([Chapter 8.3](#ch-8-3)) fetches its six models through it, and its `store.tinyllama`
  probe checks the routes against the model the kit verified.
- The cookbook's model-backed tests ([Part 14](#ch-14-1)) run on Juno's default model:
  `-Djuno.test.model.id=moondream2` picks the other model of the list,
  `-Djuno.test.model=<file>` a file of your own.
