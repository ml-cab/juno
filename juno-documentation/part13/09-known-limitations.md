(ch-13-9)=
# 13.9. Known Limitations

One list, by subsystem, of what Juno does not do yet. Each entry fails closed or warns where it
applies; nothing here is silently ignored. Chapters that describe the feature link back here.

## Platforms and backends

- **Windows has no GPU backend.** The CUDA backend loads Linux library names only; Windows runs on
  the CPU ([Chapter 6.3](#ch-6-3)). macOS runs on the CPU.
- **ROCm runs the weight matmuls only.** Attention, packed K-quant weights and the device-resident
  regions are CUDA-only; on ROCm attention runs on the CPU ([Chapter 13.6](#ch-13-6)).
- **Native CPU kernels exist for Linux on x86-64 only.** Windows, macOS and ARM run the Java kernels
  ([Chapter 13.7](#ch-13-7)).
- **Very short prompts prefill more slowly on the 256-bit Java kernels**, the default with AVX2 or wider where the
  native kernels do not run, than on the 128-bit ones ([Chapter 13.7](#ch-13-7)).

## Models

- **Refused architectures:** Gemma, Qwen3.5 and anything without a verified handler
  ([Chapter 1.4](#ch-1-4)).
- **CPU-only handlers:** Phi-2 (and so moondream2) and Qwen3-MoE compute on the CPU on any backend.
- **Qwen3 files with YaRN-scaled RoPE** rotate on the host inside the GPU regions.
- **Phi-3.5-mini** and other Phi-3 files with long/short RoPE factors are limited to their
  original training context (4,096 tokens on Phi-3.5-mini).
- **Unimplemented pre-tokenizer splits** are refused at load ([Chapter 3.9](#ch-3-9)).
- **`<s>` and `</s>` written inside a text** are tokenized as ordinary characters, not as the control
  tokens they name, where a model's own tokenizer would cut them out. This includes the `</s>` that the
  TinyLlama and Mistral chat templates put after a turn; LoRA training relies on it.
- **`tokenizer.ggml.add_space_prefix = false`** is not followed on a SentencePiece file: a text starts
  with the word-boundary mark, as the models were trained ([Chapter 3.9](#ch-3-9)).
- **Phi-3-mini-4k conversions without a sliding-window key** get no window; output degrades past
  2,047 tokens ([Chapter 13.3](#ch-13-3)).

## Serving

- **`--schedule continuous`** runs in local mode only, and does not raise throughput over `static`
  for requests that arrive together ([Chapter 13.1](#ch-13-1)).
- **Batching** adds no throughput in a cluster or under `--lora-play`.
- **Embeddings** run in local mode only, outside the scheduler; a chat model runs one position per
  forward pass ([Chapter 5.5](#ch-5-5)).
- **Embedding models** (`bert`, `nomic-bert`) run on the CPU only; on the default integer kernels a
  vector differs slightly from an exact float computation (cosine above 0.998 on the store's models).
  Juno adds no query or document prefixes, and does not truncate an input over the model's context.
- **Speculative decoding** runs for single requests only; `draft-simple` is slower than plain
  decoding; the batched verify pass exists on the LLaMA-family handler only
  ([Chapter 13.8](#ch-13-8)).
- **`n` above 1** works on `/v1/chat/completions` only: `/v1/vision/chat` and the native
  `/v1/inference` return one answer (vision refuses `n` above 1 with HTTP 400), and a request with
  `x_juno_session_id` is refused, since a session holds one conversation. `user` is ignored.
- **Chat turn markers** always end a reply; there is no opt-out ([Chapter 5.2](#ch-5-2)).
- **No built-in authentication or TLS** on the REST server or the node gRPC port; put them behind
  a reverse proxy or a private network.

## Retrieval

- **Indexes live in memory** and are rebuilt on each start: no persistence, and vector search compares the query with
  every vector (no approximate index) ([Chapter 5.7](#ch-5-7)).
- **No update operation**: an update is a delete, then an add.
- **Keyword search is language-neutral**: no stemming or stop words.
- **A passage over the embedding model's input**, or a query and passage pair over the reranker's, is refused with
  the passage id, never cut.
- **The automatic mode's identifier check** counts a hyphenated name without digits (`nomic-embed-text`) as prose.
- **No REST endpoint**: retrieval is a Java API, and the console scores it with `ret-eval` ([Chapter 3.1](#ch-3-1)).

## KV cache and context

- **Context shifting** is refused in clusters and with `draft-simple`; a request with an image
  fails at the limit instead of shifting ([Chapter 13.3](#ch-13-3)).
- **Shared prompts** are not used with images, `--lora-play`, a cluster's remote nodes, or a
  quantized host KV beside an FP16 device copy ([Chapter 13.2](#ch-13-2)).
- **On a GPU, a shared prompt can change a reply's last bits**, because it moves the prefill
  windows; `--prefill-batch 1` avoids it.
- **The GPU KV copy is per request and dense**; only the host KV is paged.
- **Sessions holding an image** cannot be saved; a cluster restore needs the same layer split
  ([Chapter 13.4](#ch-13-4)).

## Structured output

- **JSON Schema:** `$ref`, `oneOf`/`anyOf`/`allOf`, `pattern`, `format`, bounds,
  `additionalProperties` schemas and type unions are refused ([Chapter 13.5](#ch-13-5)).
- **Tools** work on the Llama 3, ChatML and Qwen3 templates only, and not on `/v1/vision/chat`.

## LoRA

- **Per-request adapters** (`--lora-serve`, `x_juno_loras`) take plain LoRA adapters only (QA-LoRA
  and DoRA play through `--lora-play`), and do not combine with `--session-dir`.
- **QA-LoRA and DoRA** checkpoints play only alone at scale `1.0`.
- **LoRA training** does not support Gemma, Qwen3-MoE, Qwen3.5 or Phi-2, and ignores the GPU
  inference flags and quantized KV types ([Chapter 4.3](#ch-4-3)).
- **`--lora-play`** runs attention on the CPU and does not use the GPU decode region.
- **`lora-import`** has not been checked against third-party converter output yet
  ([Chapter 3.5](#ch-3-5)).
- **DoRA norm refresh** has no performance gate.

## Clusters

- **Tensor parallelism does not slice weights.** With `--pType tensor` every node loads and runs
  the whole model and the coordinator sums the N complete logit vectors: N times the memory and
  compute of one node, no speedup, and sampling sharper than a single node's at temperatures above
  zero ([Chapter 2.2](#ch-2-2)). The launch and `juno-master` print a warning saying so. Use
  `--pType pipeline` to split a model.
- **A lost node fails the request.** There is no retry or failover between nodes, and cluster
  membership is fixed at launch.

## Vision

- Vision is served in `local` mode only; see [Part 12](#ch-12-1) for its own list.

## See also

- [Chapter 1.4 -- Supported Models](#ch-1-4)
- [Chapter 3.4 -- Cluster Mode](#ch-3-4)
- [Chapter 12.5 -- Known Issues and Fixes](#ch-12-5)

---

[<- 13.8 Speculative Decoding](#ch-13-8) &nbsp;|&nbsp; [Table of Contents](../index.md)
