(ch-11-1)=
# 11.1. Release Notes

**Java Unified Neural Orchestration**: is a pure-Java distributed LLM inference/fine-tuning engine: GGUF loading, pipeline/tensor parallel across JVM nodes via gRPC, CUDA/ROCm acceleration through the Panama FFI (`java.lang.foreign`), LoRA training built in, and an OpenAI-compatible REST API via Javalin. Requires JDK 25+, Maven 3.8+.

License: [Apache 2.0](https://github.com/ml-cab/juno/blob/main/LICENSE)

---

# Release 0.1.3 — retrieval and adapters on the JVM (in progress)

0.1.2 was about inference. 0.1.3 adds what retrieval and adapter-based applications need around a chat model, in the same JVM: embedding models, rerankers, LoRA adapters chosen per request, several answers per prompt with token bias, and the quantization formats in common use. This section grows with the release; it is final when 0.1.3 is tagged.

## What shipped

**Embedding models on the CPU.** `./juno local` serves text encoders on `POST /v1/embeddings`, with no flag: bge-small-en v1.5 and all-MiniLM-L6-v2 (`bert`) and nomic-embed-text v1.5 (`nomic-bert`), each with the pooling its file declares. The three are in the model store with pinned files. The console embeds what you type (token count, dimensions, first values). See [Chapter 5.5](#ch-5-5).

- `dimensions` on `/v1/embeddings` for a model that publishes truncation sizes (nomic-embed-text v1.5: 768, 512, 256, 128, 64), with the model's own recipe; any other size answers 400.
- An input longer than the model's context answers 400 `context_length_exceeded`, naming the limit; nothing is truncated.
- `JunoPlayer.embed(String)` returns a text's unit-length vector for an embedding model and a chat model alike.
- `./juno test` runs six checks on an embedding model.

**Rerankers.** `POST /v1/rerank` (`query`, `documents`, `top_n`; results sorted by `relevance_score`) scores each document against the query with a reranker, which reads the query and the document together and orders retrieved candidates more precisely than embeddings alone. `./juno local` serves a reranker file with no flag; the console ranks `query || document || document ...`; `JunoPlayer.rerank(query, documents)` does the same from the JVM, and `./juno test` runs five checks. Ten rerankers are in the model store, across six model families: bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v2-base-multilingual, Qwen3-Reranker 0.6B (a decoder reranker), gte-multilingual-reranker-base, gte-reranker-modernbert-base, jina-reranker-v1-tiny-en and -turbo-en, ms-marco-MiniLM-L6-v2 and -L12-v2. Each one's scores were checked against an independent float64 implementation of the published model. See [Chapter 5.6](#ch-5-6).

**Retrieval in the JVM.** A new module, `cab.ml:retrieval`, finds the passages that answer a question with Juno alone: keyword search (BM25, identifiers such as error codes and flags kept whole) beside exact vector search over the embedding models, fused by reciprocal rank, optionally reordered by a reranker, with deletes. `Retriever` searches in one call; its default automatic mode adds keyword search only for a question that holds an identifier, so plain prose gets exactly the vector result. Measured on this documentation, keyword search helped the identifier questions with both store embedding models and not the prose ones. The `eval` package and `./juno ret-eval` score the modes on your own documents and questions and write a self-contained HTML report. The private RAG, ticket triage and adapter router showcases now use it. See [Chapter 5.7](#ch-5-7).

- Some public reranker files carry conversion defects, and Juno corrects them rather than serving wrong scores: `--ggufRopeFix` (default `true`) replaces, in memory, the rotary settings the public gte-multilingual-reranker-base file states wrongly; for the jina-reranker-v1 and ms-marco-MiniLM files, which lost a layer of the model, Juno reads that layer from the model's published `model.safetensors` saved beside the GGUF, and the model store downloads and verifies both files (an entry's `companion`). See [Chapters 5.6](#ch-5-6) and [3.11](#ch-3-11).

**LoRA adapters chosen per request.** `--lora-serve name=path[:scale],...` loads several adapters, and each request picks its own with `x_juno_loras` (`[{"name", "scale"}]`); a request without it gets the base model, and `--lora-play` stays the process-wide overlay. The output equals the merged adapter's. Local mode, both schedules, and a pipeline-parallel cluster carry the selection; `JunoPlayer` takes it per call and `JunoHttpClient.withLoras` sends it. See [Chapter 4.4](#ch-4-4).

**Adapter profiles and dataset reports.** `./juno lora --profile-model <embedding model>` embeds the training set before each training command and writes a dataset report (near-duplicate pairs, outliers, groups) beside the adapter; `/save` also writes `<adapter>.profile.json`, which describes what the adapter knows so a router can send each request to the nearest adapter. See [Chapter 4.3](#ch-4-3).

**Several choices and token bias.** `/v1/chat/completions` honours `n` (several independent answers to one prompt; with `seed` s, answer i equals a single request with seed s + i) and `logit_bias` (ban or favour tokens; previously accepted and ignored), in local mode and on a cluster, on both schedules. `logit_bias` also works on the native `/v1/inference` (`sampling.logitBias`) and `/v1/vision/chat`. New flags `--max-bias-entries` (default 300), `--max-choices` (default 16) and `--choices-stream interleaved|sequential` set the limits; `JunoPlayer.chat(messages, params)` and `choices(messages, n, params)` give the same to the JVM facade. See [Chapter 5.2](#ch-5-2).

**More quantization formats, and `./juno quantize`.** Juno now loads Q4_1, Q5_0 and Q5_1 and the importance-quantized formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, on the CPU and the GPU. On CUDA, Q2_K, Q3_K, Q8_0, Q4_0 and IQ4_NL weights now stay packed on the device (`--mmq`) instead of being expanded at upload. `./juno quantize --model-path <F32, F16 or BF16 GGUF> --type Q4_K` writes a quantized copy in any of Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K and Q2_K. See [Chapters 1.4](#ch-1-4) and [3.1](#ch-3-1).

**GPU memory you can plan for.** Before it uploads a model, Juno logs what the weights will take on the card, counted matrix by matrix, and `--gpu-layers auto` stops by that figure. A format without a packed GPU kernel is announced once at startup, with its size in the file and on the device ([Chapter 13.6](#ch-13-6)). An adapter loaded with `--lora-play` or `--lora-serve` no longer changes how the weights are held: they stay packed, or take 2 bytes each, where they took 4 ([Chapter 4.4](#ch-4-4)). BF16 models run on the CPU and the GPU. `./juno cluster` accepts `--gpu-layers`, `--mmq` and `--gpu-attention`.

**Cookbook showcases.** Three new modules in `juno-cookbook` show these features end to end, on Juno alone, as an outside Java team would build them: `private-rag` (questions over a folder of documents: an embedding model retrieves, a reranker reorders, a chat model answers with citations), `ticket-triage` (support tickets routed to queues by their nearest labelled examples, with a generative vote from `n` and `logit_bias` as a cross-check), and `adapter-router` (a Spring Boot front-end that sends each request to the LoRA adapter whose profile is nearest, between processes or per request). See [Part 14](#ch-14-1).

**An abandoned stream stops.** When a streaming client closes its connection, the server ends that generation within a token or two instead of computing the rest of the reply for nobody; other requests continue. See [Chapter 5.3](#ch-5-3).

**A repeated prompt streams like the first one.** On the static schedule, a streamed chat reply to a prompt that was already cached in full left out its first chunk, the one with the assistant role and the AI disclosure. Every streamed chat reply now opens with it.

**A damaged model file is refused by name.** A GGUF file that is cut short, or states a length or count it cannot hold, is refused with one line saying where (`model.gguf is damaged or incomplete: ...`) instead of an out-of-memory or buffer error.

**Long prompts encode in milliseconds.** On SentencePiece models (TinyLlama, Phi-3, Mistral, LLaVA) the time to tokenize a prompt grew with the square of its length and reached seconds for a few thousand words, before the first token was computed. It no longer does, and the tokens are the same.

**Native CPU kernels.** On Linux on x86-64, matmuls over Q4_K, Q5_K, Q6_K and Q8_0 weights run a small native library carried in the jar, with the VNNI byte dot product where the CPU has it and AVX2 otherwise. There is nothing to install; every other system and CPU runs the Java kernels. `-Djuno.cpu.nativeKernels=off` turns them off. See [Chapter 13.7](#ch-13-7).

**CPU kernels at the CPU's own width.** On a CPU with 256-bit integer instructions (AVX2 or wider) the Java integer kernels for the same formats now run 256-bit lanes by default, with a prefill kernel reworked for that width; other CPUs keep the 128-bit kernels. `-Djuno.cpu.integerWidth=128` restores the earlier choice. See [Chapter 13.7](#ch-13-7).

**The model store.** Entries carry a `capability` (`chat`, `vision`, `embedding`, `rerank`); embedding entries list their pooling, their `dimensions` sizes and the query/document prefixes the model expects; an entry may name a `companion` file that the store downloads, verifies and deletes with the model. See [Chapter 3.11](#ch-3-11).

## Behaviour changes when upgrading from 0.1.2

- **`/v1/embeddings` vectors are unit length by default**, for chat models too (0.1.2 returned the raw pooled vector). Send `"x_juno_normalize": false` for the raw vector.
- **`tokenizer.ggml.model = bert` vocabularies are no longer read as SentencePiece**: they load only as embedding models or rerankers.
- **`logit_bias` is applied** where 0.1.2 accepted and ignored it, and **`n` above 1 is served** where 0.1.2 answered 400.
- **A reranker file is no longer loaded as a chat model**: `./juno cluster`, `lora` and `merge` refuse it, naming the file.
- **TinyLlama files whose merge scores are all zero are tokenized as the model was trained.** Most public TinyLlama 1.1B Chat GGUFs are such files. Juno now merges by the file's merges list ([Chapter 3.9](#ch-3-9)), so the same text gives other, usually fewer, tokens: `usage.prompt_tokens` and replies change. A LoRA adapter trained on such a file with an earlier version still loads, but its answers can shift, because part of what it learned was tied to the old tokens; train it again if recall matters.
- **LoRA training stops on the mean loss of a pass**: the loss targets, the overfit guard and the reported loss (`finalTrainLoss` too) are the mean over every scored token of a pass, where 0.1.2 took the pass's last optimizer update, which could hold no token of the answer ([Chapter 4.3](#ch-4-3)). The number of passes to a target changes. **The default QA target (`--lora-loss-target-qa`) is `0.5`, from `1.2`**: TinyLlama 1.1B Chat did not yet recall a single trained fact at a mean of `1.2`.
- **moondream2 and Phi-2 files are tokenized with GPT-2's split**, which their vocabulary was trained with and the files do not declare ([Chapter 3.9](#ch-3-9)). Line breaks, and runs of spaces and tabs, give other tokens, so moondream2's prompt, its `usage.prompt_tokens` and its answers can change.
- **Greedy replies can change on a CPU with AVX2 or wider**: the native and 256-bit kernels sum in a different order, so results differ in the last bits ([Chapter 13.7](#ch-13-7)).
- **A control token written in a text is one token whatever it looks like**, where the file declares it one ([Chapter 3.9](#ch-3-9)); only pieces of the form `<...>` were. A literal `<unk>` is one token on files that declare the piece "unknown", too.
- **Phi-3 and Qwen3 models keep their output projection packed on the GPU, and weights stay packed or FP16 under an adapter.** Both take less device memory, and replies can change in wording.
- **An adapter trained with `--lora-targets all` now takes full effect on LLaMA-family models.** While a prompt was read as a batch, 0.1.2 left out its parts on projections other than Q and V. Replies through such an adapter change.
- **A file whose rotary settings or layers are known to be defective is corrected or refused at load**, never served as it is: see `--ggufRopeFix` and the companion file above.

## Known limitations

Embedding models and rerankers run on the CPU only and in local mode only; cluster, LoRA, merge and the text-generation routes refuse them. Juno adds no query or document prefixes. On the default integer kernels a vector differs slightly from an exact float computation. Per-request adapters take plain LoRA adapters only (QA-LoRA and DoRA play through `--lora-play`) and do not combine with `--session-dir`. The IQ formats run the float-activation CPU kernels. The full list is [Chapter 13.9](#ch-13-9).

---

# Release 0.1.2 — the inference engine

0.1.1 made LoRA fast. 0.1.2 is about inference: image-to-text models, a GPU path where whole layers run on the device, CPU kernels on the Vector API, a serving stack (batching, KV cache options, sessions, structured output, tools, embeddings), and a model loader that refuses what it cannot compute correctly.

## What shipped

**Vision (image-to-text).** LLaVA-1.5/1.6, llava-phi-3-mini and moondream2, two-file and embedded-GGUF, over `POST /v1/vision/chat`. See [Part 12](#ch-12-1).

**GPU (CUDA).** Everything below is on by default (`auto`); see [GPU tuning](#ch-13-6).

- Partial layer offload: `--gpu-layers auto` places as many layers as fit, keeping room for the forward pass, so a model larger than the card runs.
- Packed K-quant weights (`--mmq`): Q4_K/Q5_K/Q6_K stay packed on the device, for decode and for prefill.
- GPU attention (`--gpu-attention`): streaming online-softmax kernel over a device copy of the KV, FP16 or quantized.
- Device-resident decode (`--gpu-residency`): a whole layer per token runs on the device, for single requests and for batches, on the LLaMA family, Qwen2, Phi-3 and Qwen3.
- Device-resident prefill windows, with long windows split into bounded launches.

**CPU.** Integer dot-product kernels on 8-bit activations for Q4_K/Q5_K/Q6_K/Q8_0 (decode, cache-blocked prefill, batched decode), one `--threads` worker pool, low per-token allocation. See [CPU tuning](#ch-13-7).

**Serving.**

- Static micro-batching (`--parallel`, `--batch-window-ms`) and a continuous schedule with paged KV and chunked prefill (`--schedule continuous`). Batched replies equal single-request replies. See [Chapter 13.1](#ch-13-1).
- KV cache types `f16` (new default), `f32`, `q8_0`, `q4_0` on host and device; paged KV with copy-on-write sharing and idle-page reclaim; prompts shared across requests (`--prefix-cache-tokens`). See [Chapter 13.2](#ch-13-2).
- Context shifting (`--context-shift`, per request) and sliding-window attention from the GGUF. See [Chapter 13.3](#ch-13-3).
- Sessions saved to and restored from disk over REST (`--session-dir`). See [Chapter 13.4](#ch-13-4).
- Speculative decoding (`--spec-type ngram-simple|draft-simple`), output identical to plain decoding. See [Chapter 13.8](#ch-13-8).

**API.**

- OpenAI `stop`, `seed`, `presence_penalty`, `min_tokens`; `response_format` `json_object` / `json_schema`; GBNF grammars (`x_juno_grammar`, `--grammar-file`, `--json-schema-file`). See [Chapter 13.5](#ch-13-5).
- Function calling (`tools`, `tool_choice`) on Llama 3, ChatML and Qwen3 templates.
- `POST /v1/embeddings` (`--embeddings`, `--pooling`). See [Chapter 5.5](#ch-5-5).
- Session endpoints `POST /v1/sessions/{id}/save|restore`, `DELETE /v1/sessions/{id}`.

**Models and loading.**

- GGUF-embedded chat templates (restricted Jinja), `--hf` downloads from the Hugging Face Hub, `gguf-info`. See [Chapter 3.9](#ch-3-9).
- Byte-level BPE pre-tokenizer splits (`tokenizer.ggml.pre`) for Qwen2/Qwen3 and Llama 3.
- Qwen2/Qwen2.5 and Qwen3 brought to full support, including the GPU paths and LoRA.

**LoRA.** Multi-adapter playback with per-adapter scales (`--lora-play a.lora:0.5,b.lora:1.0`), GGUF-LoRA import (`lora-import`), packed weights under `--lora-play` on CUDA.

**Operations and observability.** Heap derived from the model file; `health` command and `--health` sidecar; node logs (`JUNO_NODE_LOG_DIR`) and loopback-only forked nodes; one JFR settings file for every recording, per-operation and prefill-window spans, device copy and kernel totals, GC and allocation figures in `metrics.json`. The hardware validation kit lives in the [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository.

## Behaviour changes when upgrading from 0.1.1

- **GPU defaults are `auto`.** `--gpu-layers`, `--mmq`, `--gpu-attention` and `--gpu-residency` are on wherever CUDA is present. Greedy output on the GPU can part from the CPU path after some tokens; `--gpu-attention off` restores CPU parity.
- **Host KV is `f16`** by default (was float32).
- **`temperature: 0` selects greedy decoding** on every surface.
- **The heap is derived from the model file** (×1.5 + 2 GiB, 4g..48g) instead of a fixed `4g`.
- **Unverified architectures and pre-tokenizers are refused at load**, Gemma included. See [Chapter 1.4](#ch-1-4).
- **Replies end at the first chat turn marker** (role headers included); there is no opt-out.
- **`-Djuno.simd.pool.size` is refused**; use `--threads`.
- **`x_juno_loras` is refused** (HTTP 400) on every schedule.

## Fixes

Fixed during 0.1.2, each one an incorrect reply or a hang in some configuration: NaN gradients in GPU LoRA training on 8 GB cards; a moondream2 prefill hang; a decode-batch offset error; KV corruption in speculative decoding; reuse of a stale cached prefix in batched requests; a stale device KV copy read after replacement; wrong Phi-3.5 RoPE factors; a GPU attention race and out-of-memory hangs; KV not released after failed requests; unescaped control characters in SSE; Qwen2 KV under LoRA; Windows launcher flag handling.

## Known limitations

Windows runs on the CPU only; ROCm runs the weight matmuls only; the continuous schedule and embeddings are local-mode only; `draft-simple` speculation is slower than plain decoding. The full list is [Chapter 13.9](#ch-13-9).

---

# Release 0.1.1 — LoRA on GPU, finally fast

This is the LoRA release: real GPU training, multi-arch adapters, a rebuilt docs site, AI disclosure on outputs, and Windows parity for API / play / merge.

## `/train-qa` — measured on TinyLlama

Command (both releases):

GPU execution:

```bash
./juno lora --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```
CPU execution:

```bash
./juno lora --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --cpu
```

Prompt: `/train-qa What is my name? A: Juno`

| | **0.1.1 CUDA** | **0.1.1 CPU** | **0.1.0 CUDA** | **0.1.0 CPU** |
|---|---:|---:|---:|---:|
| Passes to target | 12 | 12 | 31 | 31 |
| Train loss | 0.95 | 0.95 | 1.15 | 1.15 |
| Time per pass | **2.5 s** | 47.6 s | ~47 s | ~82 s |
| **Total** | **30 s** | **571 s** | **1455 s** | **2554 s** |

- **0.1.1 CUDA vs CPU:** ~**19×** (30 s vs 571 s).
- **0.1.1 CUDA vs 0.1.0 “GPU”:** ~**48×** wall time for the same fact (30 s vs 1455 s) — 0.1.0 did not yet have the frozen-weight GPU training path.
- 0.1.1 also reaches target in **12** passes instead of **31**, with completion-only loss, AdamW, schedules, and a loss→target progress bar.

Startup in 0.1.1 makes the path explicit: `Training on CUDA (auto-selected) · microbatch size 8` (or CPU with a clear warning when `--cpu` is set).

## What else shipped

- **LoRA toolkit:** rsLoRA, DoRA, AdamW, LR schedules, dropout, validation, LoRA+, checkpoint v2, microbatch GEMM + VRAM fallback.
- **Architectures:** LoRA training for Qwen2, Phi-3, dense Qwen3 (plus LLaMA-family).
- **Workflow:** `/train-file-qa`, `POST /v1/lora/train-file-qa`, JFR LoRA metrics, cleaner `/reset`.
- **Docs:** [juno-documentation](https://ml.cab/juno-documentation) (MyST book).
- **Compliance UX:** “The replies are generated by an AI system.”
- **Windows:** `--api-port`, `--lora-play`, `merge` on `juno.bat` / `run.bat`.

---

## Release 0.1.0 Highlights

### Distributed inference

- **Pipeline parallel**: contiguous layer blocks across JVM nodes; activations flow serially over gRPC.
- **Tensor parallel**: the coordinator broadcasts tokens to every node and sums their logits.
  (Corrected later: the per-node head/FFN weight slicing was never implemented; every node runs
  the whole model. See [Distributed inference](#ch-2-2).)
- Zero sidecar processes: coordinator (**juno-master**) and workers (**juno-node**) are shaded JVM jars.

### GPU acceleration

- **NVIDIA CUDA 12.x / cuBLAS** and **AMD ROCm 6+ / rocBLAS** via Panama FFI (`java.lang.foreign`).
- Auto-selection at startup: CUDA → ROCm → CPU. Override with `-Djuno.gpu.backend=cuda|rocm|auto`.
- Device-resident FP16 weights; automatic CPU quantised fallback on VRAM OOM.

### LoRA fine-tuning

- In-process training REPL: `./juno lora`
- Inference overlay: `--lora-play PATH` (local, cluster, AWS)
- Native merge to standalone GGUF: `./juno merge` (patched tensors stored as F32)
- Train-file scheduling: `--lora-chunk-tokens` (default 32; recommend 128 for files),
  `--lora-max-train-tokens` seeded corpus caps
- Train device: `--lora-train-device auto|gpu|cpu` (`gpu` fails closed if unavailable)
- Microbatch: `--lora-microbatch N` / `LORA_MICROBATCH` (default 8; `1` = FP16 sequential);
  VRAM OOM auto-retries FP16 then CPU under `auto`
- **GPU LoRA training** (LLaMA/Qwen2): resident FP32 forward/transpose + microbatched GEMM
  (default batch 8); adapters/Adam on host. See [Performance methodology](#ch-7-2).
- Multi-arch resident GPU transpose: LLaMA-family, Qwen2, Phi-3 (fused physical), dense Qwen3
  via shared `LoraResidentWeights` (FP32→FP16→CPU VRAM ladder under `auto`)

### OpenAI-compatible REST

- `POST /v1/chat/completions` (blocking + SSE)
- `GET /v1/models`, `GET /v1/models/{model}`
- Enable with `--api-port N` on `./juno local` or cluster mode
- Juno extensions: `x_juno_priority`, `x_juno_session_id`, `x_juno_top_k`

### JVM integration

- Maven BOM: `cab.ml:juno-bom:0.1.0`
- Facade API: `JunoPlayer`, `LoraTrainer`, `JunoHttpClient`
- See [Quickstart: JVM embedding](#ch-1-3)

### Observability

- Custom JFR events across matmul, forward pass, token generation, LoRA training
- Health dashboard with per-node CPU load, coordinator P99 latency, node throughput
- Performance matrix: [juno_test_matrix.html](https://ml.cab/juno_test_matrix.html)

---

## Requirements

| Component | Version |
|-----------|---------|
| JDK | 25+ |
| Maven (build from source) | 3.9+ |
| NVIDIA GPU (optional) | CUDA 12.x + driver |
| AMD GPU (optional) | ROCm 6+ + driver |

CPU-only inference requires no GPU stack. The `./juno` launcher enforces JDK 25 at startup.

---

## Supported models

GGUF (and llamafile) models of the LLaMA family (Llama, Mistral, TinyLlama), Qwen2/Qwen2.5,
Phi-3/Phi-3.5, Qwen3, Qwen3-MoE and Phi-2. Gemma, Qwen3.5 and any other architecture are refused at
load. The full matrix is [Chapter 1.4](#ch-1-4).

Quantizations: F32, F16, BF16, Q8_0, Q4_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.

---

## Quick start

```bash
mvn clean package -DskipTests

# Download a GGUF, then:
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# With OpenAI-compatible API:
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8080
```

Full reference: [Table of Contents](../index.md)

---

## Known limitations (0.1.0)

- **Text only**: image or multimodal message content is not supported.
- **OpenAI `n > 1`**: rejected with HTTP 400; only single completions.
- **Partial OpenAI compatibility**: `logit_bias` and `user` remain ignored for client compatibility. `stop`, `seed`, and `presence_penalty` are honored on `/v1/chat/completions`. `response_format` `json_object` / `json_schema` constrain decode; unsupported schema keywords return HTTP 400.
- **No built-in auth or TLS** on the REST server; configure at the reverse proxy or network layer for production.
- **LoRA merge / redistribution** may trigger model-license obligations; see [LoRA and merge licensing](#ch-9-3).
- **EU AI Act**: compliance-oriented features (AI disclosure, audit logging, auth) are not yet built in; see [EU AI Act compliance](#ch-9-7).

---

## Documentation map

| Document | Purpose |
|----------|---------|
| [README.md](https://github.com/ml-cab/juno/blob/main/README.md) | Overview and entry points |
| [Table of Contents](../index.md) | Full documentation table of contents |
| [Architecture overview](#ch-2-1) | Internal architecture |
| [README.md](https://github.com/ml-cab/juno/blob/main/README.md) | Feature summary |
| [LoRA concepts](#ch-4-1) | LoRA training and merge |
| [Performance methodology](#ch-7-2) | Benchmark methodology |
| [Legal and compliance](#ch-9-1) | Model weights and merge Q&A |
| [SECURITY.md](https://github.com/ml-cab/juno/blob/main/SECURITY.md) | Vulnerability reporting |
| [api/src/main/resources/juno-api.yaml](https://github.com/ml-cab/juno/blob/main/api/src/main/resources/juno-api.yaml) | OpenAPI spec |

Developer session history: [Changelog](#ch-11-2)

---

## Upgrade / migration

Upgrading from 0.1.1: read "Behaviour changes when upgrading from 0.1.1" in the 0.1.2 section
above. Artifacts publish under `cab.ml`; import the BOM:

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>cab.ml</groupId>
      <artifactId>juno-bom</artifactId>
      <version>0.1.2</version>
      <type>pom</type>
      <scope>import</scope>
    </dependency>
  </dependencies>
</dependencyManagement>
```

---

[<- 10.6 Contributors](#ch-10-6) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [11.2 Changelog ->](#ch-11-2)
