# Juno 0.1.3 Release Notes (in progress)

Juno is a pure-Java distributed LLM inference/fine-tuning engine. Requires JDK 25+, Maven 3.8+. Full documentation: [juno-documentation](https://ml.cab/juno-documentation).

**Juno 0.1.3 — embedding models (in progress)**

0.1.2 was about inference. 0.1.3 adds dedicated embedding models. This section grows with the release; it is final when 0.1.3 is tagged.

### What shipped

**Embedding models on the CPU.** `./juno local` serves text encoders on `POST /v1/embeddings`, with no flag: bge-small-en v1.5 and all-MiniLM-L6-v2 (`bert`) and nomic-embed-text v1.5 (`nomic-bert`), each with the pooling its file declares. The three are in the model store with pinned files. The console embeds what you type (token count, dimensions, first values). See documentation chapter 5.5.

- `dimensions` on `/v1/embeddings` for a model that publishes truncation sizes (nomic-embed-text v1.5: 768, 512, 256, 128, 64), with the model's own recipe; any other size answers 400.
- An input longer than the model's context answers 400 `context_length_exceeded`, naming the limit; nothing is truncated.
- `JunoPlayer.embed(String)` returns a text's unit-length vector for an embedding model and a chat model alike.
- `./juno test` runs six checks on an embedding model.
- The model store's entries carry a `capability` (`chat`, `vision`, `embedding`); embedding entries list their pooling, their `dimensions` sizes and the query/document prefixes the model expects. See documentation chapter 3.11.

**Several choices and token bias.** `/v1/chat/completions` honours `n` (several independent answers to one prompt; with `seed` s, answer i equals a single request with seed s + i) and `logit_bias` (ban or favour tokens; previously accepted and ignored), in local mode and on a cluster, on both schedules. `logit_bias` also works on the native `/v1/inference` (`sampling.logitBias`) and `/v1/vision/chat`. New flags `--max-bias-entries` (default 300), `--max-choices` (default 16) and `--choices-stream interleaved|sequential` set the limits; `JunoPlayer.chat(messages, params)` and `choices(messages, n, params)` give the same to the JVM facade. See documentation chapter 5.2.

### Behaviour changes when upgrading from 0.1.2

- **`/v1/embeddings` vectors are unit length by default**, for chat models too (0.1.2 returned the raw pooled vector). Send `"x_juno_normalize": false` for the raw vector.
- **`tokenizer.ggml.model = bert` vocabularies are no longer read as SentencePiece**: they load only as embedding models.

### Known limitations

Embedding models run on the CPU only and in local mode only; cluster, LoRA, merge and the text-generation routes refuse them. Juno adds no query or document prefixes. On the default integer kernels a vector differs slightly from an exact float computation. The full list is documentation chapter 13.9.

---

# Juno 0.1.2 Release Notes

Juno is a pure-Java distributed LLM inference/fine-tuning engine — GGUF loading, pipeline/tensor parallel across JVM nodes via gRPC, CUDA/ROCm acceleration through the Panama FFI (`java.lang.foreign`), LoRA training built in, and an OpenAI-compatible REST API via Javalin. Requires JDK 25+, Maven 3.8+. Full documentation: [juno-documentation](https://ml.cab/juno-documentation).

**Juno 0.1.2 — the inference engine**

0.1.1 made LoRA fast. 0.1.2 is about inference: image-to-text models, a GPU path where whole layers run on the device, CPU kernels on the Vector API, a serving stack (batching, KV cache options, sessions, structured output, tools, embeddings), and a model loader that refuses what it cannot compute correctly.

### What shipped

**Vision (image-to-text).** LLaVA-1.5/1.6, llava-phi-3-mini and moondream2, two-file and embedded-GGUF, over `POST /v1/vision/chat`. See documentation part 12.

**GPU (CUDA).** Everything below is on by default (`auto`); see GPU tuning (documentation chapter 13.6).

- Partial layer offload: `--gpu-layers auto` places as many layers as fit, keeping room for the forward pass, so a model larger than the card runs.
- Packed K-quant weights (`--mmq`): Q4_K/Q5_K/Q6_K stay packed on the device, for decode and for prefill.
- GPU attention (`--gpu-attention`): streaming online-softmax kernel over a device copy of the KV, FP16 or quantized.
- Device-resident decode (`--gpu-residency`): a whole layer per token runs on the device, for single requests and for batches, on the LLaMA family, Qwen2, Phi-3 and Qwen3.
- Device-resident prefill windows, with long windows split into bounded launches.

**CPU.** Integer dot-product kernels on 8-bit activations for Q4_K/Q5_K/Q6_K/Q8_0 (decode, cache-blocked prefill, batched decode), one `--threads` worker pool, low per-token allocation. See CPU tuning (documentation chapter 13.7).

**Serving.**

- Static micro-batching (`--parallel`, `--batch-window-ms`) and a continuous schedule with paged KV and chunked prefill (`--schedule continuous`). Batched replies equal single-request replies. See documentation chapter 13.1.
- KV cache types `f16` (new default), `f32`, `q8_0`, `q4_0` on host and device; paged KV with copy-on-write sharing and idle-page reclaim; prompts shared across requests (`--prefix-cache-tokens`). See documentation chapter 13.2.
- Context shifting (`--context-shift`, per request) and sliding-window attention from the GGUF. See documentation chapter 13.3.
- Sessions saved to and restored from disk over REST (`--session-dir`). See documentation chapter 13.4.
- Speculative decoding (`--spec-type ngram-simple|draft-simple`), output identical to plain decoding. See documentation chapter 13.8.

**API.**

- OpenAI `stop`, `seed`, `presence_penalty`, `min_tokens`; `response_format` `json_object` / `json_schema`; GBNF grammars (`x_juno_grammar`, `--grammar-file`, `--json-schema-file`). See documentation chapter 13.5.
- Function calling (`tools`, `tool_choice`) on Llama 3, ChatML and Qwen3 templates.
- `POST /v1/embeddings` (`--embeddings`, `--pooling`). See documentation chapter 5.5.
- Session endpoints `POST /v1/sessions/{id}/save|restore`, `DELETE /v1/sessions/{id}`.

**Models and loading.**

- GGUF-embedded chat templates (restricted Jinja), `--hf` downloads from the Hugging Face Hub, `gguf-info`. See documentation chapter 3.9.
- Byte-level BPE pre-tokenizer splits (`tokenizer.ggml.pre`) for Qwen2/Qwen3 and Llama 3.
- Qwen2/Qwen2.5 and Qwen3 brought to full support, including the GPU paths and LoRA.

**LoRA.** Multi-adapter playback with per-adapter scales (`--lora-play a.lora:0.5,b.lora:1.0`), GGUF-LoRA import (`lora-import`), packed weights under `--lora-play` on CUDA.

**Operations and observability.** Heap derived from the model file; `health` command and `--health` sidecar; node logs (`JUNO_NODE_LOG_DIR`) and loopback-only forked nodes; one JFR settings file for every recording, per-operation and prefill-window spans, device copy and kernel totals, GC and allocation figures in `metrics.json`. The hardware validation kit lives in the [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository.

### Behaviour changes when upgrading from 0.1.1

- **GPU defaults are `auto`.** `--gpu-layers`, `--mmq`, `--gpu-attention` and `--gpu-residency` are on wherever CUDA is present. Greedy output on the GPU can part from the CPU path after some tokens; `--gpu-attention off` restores CPU parity.
- **Host KV is `f16`** by default (was float32).
- **`temperature: 0` selects greedy decoding** on every surface.
- **The heap is derived from the model file** (×1.5 + 2 GiB, 4g..48g) instead of a fixed `4g`.
- **Unverified architectures and pre-tokenizers are refused at load**, Gemma included. See documentation chapter 1.4.
- **Replies end at the first chat turn marker** (role headers included); there is no opt-out.
- **`-Djuno.simd.pool.size` is refused**; use `--threads`.
- **`x_juno_loras` is refused** (HTTP 400) on every schedule.

### Fixes

Fixed during 0.1.2, each one an incorrect reply or a hang in some configuration: NaN gradients in GPU LoRA training on 8 GB cards; a moondream2 prefill hang; a decode-batch offset error; KV corruption in speculative decoding; reuse of a stale cached prefix in batched requests; a stale device KV copy read after replacement; wrong Phi-3.5 RoPE factors; a GPU attention race and out-of-memory hangs; KV not released after failed requests; unescaped control characters in SSE; Qwen2 KV under LoRA; Windows launcher flag handling.

### Known limitations

Windows runs on the CPU only; ROCm runs the weight matmuls only; the continuous schedule and embeddings are local-mode only; `draft-simple` speculation is slower than plain decoding. The full list is documentation chapter 13.9.

---

# Juno 0.1.1 Release Notes

Juno is a pure-Java distributed LLM inference/fine-tuning engine — GGUF loading, pipeline/tensor parallel across JVM nodes via gRPC, CUDA/ROCm acceleration through the Panama FFI (`java.lang.foreign`), LoRA training built in, and an OpenAI-compatible REST API via Javalin. Requires JDK 25+, Maven 3.9+.

**Juno 0.1.1 — LoRA on GPU, finally fast**

This is the LoRA release: real GPU training, multi-arch adapters, a rebuilt docs site, AI disclosure on outputs, and Windows parity for API / play / merge.

### `/train-qa` — measured on TinyLlama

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

### What else shipped

- **LoRA toolkit:** rsLoRA, DoRA, AdamW, LR schedules, dropout, validation, LoRA+, checkpoint v2, microbatch GEMM + VRAM fallback.
- **Architectures:** LoRA training for Qwen2, Phi-3, dense Qwen3 (plus LLaMA-family).
- **Workflow:** `/train-file-qa`, `POST /v1/lora/train-file-qa`, JFR LoRA metrics, cleaner `/reset`.
- **Docs:** [juno-documentation](https://ml.cab/juno-documentation) (MyST book).
- **Compliance UX:** “The replies are generated by an AI system.”
- **Windows:** `--api-port`, `--lora-play`, `merge` on `juno.bat` / `run.bat`.

---


# Juno 0.1.0 Release Notes

**Java Unified Neural Orchestration.** Distributed LLM inference and fine-tuning in pure Java.

License: [Apache 2.0](LICENSE)

Full documentation: **[ml.cab/juno-documentation](https://ml.cab/juno-documentation)**

---

## Requirements

| Component | Version |
|---|---|
| JDK | 25+ |
| Maven (build from source) | 3.9+ |
| NVIDIA GPU (optional) | CUDA 12.x + driver |
| AMD GPU (optional) | ROCm 6+ + driver |

CPU-only inference requires no GPU stack. The `./juno` launcher enforces JDK 25 at startup.

Full requirements: [1.1 Requirements](https://ml.cab/juno-documentation/requirements/).

---

## What is in this release

| Area | Documentation |
|---|---|
| Distributed inference, GPU acceleration, architecture | [Part 2. Architecture](https://ml.cab/juno-documentation/overview/) |
| LoRA fine-tuning, GPU training, DoRA, GGUF merge | [Part 4. LoRA Fine-Tuning](https://ml.cab/juno-documentation/concepts/) |
| OpenAI-compatible and Juno-native REST API | [Part 5. REST API](https://ml.cab/juno-documentation/juno-native-api/) |
| JFR events, health dashboard, performance matrix | [Part 7. Observability and Performance](https://ml.cab/juno-documentation/jfr-and-metrics/) |
| Supported models and quantizations | [1.4 Supported Models](https://ml.cab/juno-documentation/supported-models/) |

---

## Quick start

```bash
mvn clean package -DskipTests

# Download a GGUF, then:
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# With OpenAI-compatible API:
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8080
```

See [1.2 Quickstart: Local](https://ml.cab/juno-documentation/quickstart-local/)
and [Part 3. CLI Reference](https://ml.cab/juno-documentation/commands/).

---

## Known limitations (0.1.0)

- **Text only**: image or multimodal message content is not supported.
- **OpenAI `n > 1`**: rejected with HTTP 400; only single completions.
- **Partial OpenAI compatibility**: `logit_bias` and `user` remain ignored for
  client compatibility. `stop`, `seed`, and `presence_penalty` are honored on
  `/v1/chat/completions`; unsupported `response_format` types return HTTP 400.
- **No built-in auth or TLS** on the REST server; configure at the reverse proxy or network layer
  for production.
- **LoRA merge / redistribution** may trigger model-license obligations; see
  [9.3 LoRA and Merge Licensing](https://ml.cab/juno-documentation/lora-and-merge-licensing/).
- **EU AI Act**: compliance-oriented features (AI disclosure, audit logging, auth) are not yet
  built in; see [9.7 EU AI Act Compliance](https://ml.cab/juno-documentation/eu-ai-act-compliance/).

---

## Documentation

Full reference: **[ml.cab/juno-documentation](https://ml.cab/juno-documentation)**

| Topic | Page |
|---|---|
| Architecture | [Part 2. Architecture](https://ml.cab/juno-documentation/overview/) |
| CLI reference | [Part 3. CLI Reference](https://ml.cab/juno-documentation/commands/) |
| LoRA fine-tuning | [Part 4. LoRA Fine-Tuning](https://ml.cab/juno-documentation/concepts/) |
| REST API | [Part 5. REST API](https://ml.cab/juno-documentation/juno-native-api/) |
| Deployment | [Part 6. Deployment](https://ml.cab/juno-documentation/on-prem-cluster/) |
| Observability and performance | [Part 7. Observability and Performance](https://ml.cab/juno-documentation/jfr-and-metrics/) |
| Legal and compliance | [Part 9. Legal and Compliance](https://ml.cab/juno-documentation/license-and-patents/) |
| Contributing | [10.1 Contributing](https://ml.cab/juno-documentation/contributing/) |
| Security | [10.3 Security Policy](https://ml.cab/juno-documentation/security-policy/) |
| OpenAPI spec | [5.4 OpenAPI Spec](https://ml.cab/juno-documentation/openapi-spec/) |
| Changelog | [11.2 Changelog](https://ml.cab/juno-documentation/changelog/) |

---

## Upgrade / migration

This is the first public release. No prior version migration path.

Artifacts publish under `cab.ml` at version `0.1.0` on Maven Central. Import the BOM:

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>cab.ml</groupId>
      <artifactId>juno-bom</artifactId>
      <version>0.1.0</version>
      <type>pom</type>
      <scope>import</scope>
    </dependency>
  </dependencies>
</dependencyManagement>
```