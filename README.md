<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/juno-logo-dark.svg">
    <img src="assets/juno-logo-light.svg" alt="Juno logo" width="96" height="96">
  </picture>
</p>

# Juno

**Java Unified Neural Orchestration**

Distributed LLM inference and fine-tuning. Pure Java. No Python, no GIL, no Spring.

[![Java 25+](https://img.shields.io/badge/Java-25%2B-007396?logo=openjdk&logoColor=white)](https://openjdk.org/)
[![Maven](https://img.shields.io/badge/Build-Maven%203.8%2B-C71A36?logo=apachemaven&logoColor=white)](https://maven.apache.org/)
[![CUDA](https://img.shields.io/badge/GPU-CUDA%2012.x-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![ROCm](https://img.shields.io/badge/GPU-ROCm%206%2B-ED1C24?logo=amd&logoColor=white)](https://rocm.docs.amd.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

## 1. What is Juno

Juno runs distributed LLM inference and LoRA fine-tuning on the JVM with CUDA and ROCm GPU
acceleration via Panama FFI. No Python runtime, no sidecar processes.

Features:

- [Distributed Inference](https://ml.cab/juno-documentation/distributed-inference/): pipeline parallelism over gRPC (a tensor-parallel mode exists but does not slice weights yet)
- [GPU Acceleration](https://ml.cab/juno-documentation/gpu-acceleration/): CUDA 12.x + cuBLAS, ROCm 6+ + rocBLAS
- [LoRA Fine-Tuning](https://ml.cab/juno-documentation/concepts/): GPU training, DoRA, GGUF merge
- [OpenAI-Compatible API](https://ml.cab/juno-documentation/openai-compatible-api/) and Juno-native REST API
- [Programmatic API](https://ml.cab/juno-documentation/programmatic-api/): via JVM facade: `JunoPlayer`, `LoraTrainer`, `JunoHttpClient`
- Observability: [JFR events](https://ml.cab/juno-documentation/jfr-and-metrics/), per-node health dash-board
- [Supported Models](https://ml.cab/juno-documentation/supported-models/) and quantizations
- [Vision (image-to-text)](https://ml.cab/juno-documentation/overview-1/): LLaVA-1.5/1.6, llava-phi-3-mini, moondream2
- [Hardware validation kit](https://github.com/ml-cab/juno-test-kit): Juno's checks and readings on your machine, and the published runs

## 1.1 What's new in 0.1.2

- **Vision (image-to-text):** LLaVA-1.5/1.6, llava-phi-3-mini and moondream2 over `POST /v1/vision/chat`.
  See [12.1 Vision Overview](https://ml.cab/juno-documentation/overview-1/).
- **GPU (CUDA):** partial layer offload that fits large models on small cards, packed K-quant weights,
  GPU attention, and whole decode layers and prefill windows running on the device. All on by default.
  See [GPU Tuning](https://ml.cab/juno-documentation/gpu-tuning/).
- **CPU:** integer dot-product kernels on the JDK Vector API for Q4_K/Q5_K/Q6_K/Q8_0, with one
  `--threads` worker pool. See [CPU Tuning](https://ml.cab/juno-documentation/cpu-tuning/).
- **Serving:** static batching (`--parallel`) and a continuous schedule with paged KV
  ([Schedules and Batching](https://ml.cab/juno-documentation/schedules-and-batching/)); KV types `f16`/`f32`/`q8_0`/`q4_0` and prompts
  shared across requests ([KV Cache](https://ml.cab/juno-documentation/kv-cache/)); context shifting and sliding-window attention
  ([Context Length](https://ml.cab/juno-documentation/context-length/)); sessions saved and restored over REST
  ([Sessions](https://ml.cab/juno-documentation/sessions/)); speculative decoding ([Speculative Decoding](https://ml.cab/juno-documentation/speculative-decoding/)).
- **API:** `stop`, `seed`, `presence_penalty`, `min_tokens`, `n` (several choices), `logit_bias`; JSON mode, JSON Schema and GBNF grammars;
  function calling ([Structured Output and Tools](https://ml.cab/juno-documentation/structured-output-and-tools/)); `POST /v1/embeddings`
  with unit-length vectors and `dimensions` ([Embeddings API](https://ml.cab/juno-documentation/embeddings-api/));
  `POST /v1/rerank` with cross-encoder rerankers ([Rerank API](https://ml.cab/juno-documentation/rerank-api/)).
- **Retrieval:** `cab.ml:retrieval` searches documents in the JVM by keyword and by vector, fused by rank, with a
  reranker and an automatic mode for questions that hold identifiers; `./juno ret-eval` scores the modes on your own
  documents and writes an HTML report ([Retrieval](https://ml.cab/juno-documentation/retrieval/)).
- **Models:** GGUF-embedded chat templates, `--hf` downloads from the Hugging Face Hub, `gguf-info`,
  pre-tokenizer splits; Qwen2/Qwen2.5, Qwen3 and DeepSeek-R1-Distill-Qwen fully supported; embedding models (`bert`: bge-small,
  all-MiniLM; `nomic-bert`: nomic-embed-text) and ten rerankers in six families (bge, jina, Qwen3-Reranker,
  gte, ModernBERT, ms-marco-MiniLM) on the CPU, public files with known conversion defects corrected at load;
  unverified architectures refused at load ([Supported Models](https://ml.cab/juno-documentation/supported-models/)).
- **Quantization:** F32/F16/BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K to Q6_K and the IQ1 to IQ4 formats on CPU
  and GPU, with K-quants, Q8_0, Q4_0 and IQ4_NL packed on CUDA; `./juno quantize` writes ten of them from an
  F32/F16/BF16 file ([Supported Models](https://ml.cab/juno-documentation/supported-models/)).
- **LoRA:** several adapters at once with scales, GGUF-LoRA import, adapters picked per request
  (`--lora-serve` and `x_juno_loras`, [Inference with a Trained Adapter](https://ml.cab/juno-documentation/inference-with-adapter/)),
  and a dataset report and adapter profile written with training
  ([Training Guide](https://ml.cab/juno-documentation/training-guide/)).
- **Hardware validation kit:** one command runs Juno's checks and readings on your machine and packs one
  results zip; see the [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository.

Upgrading from 0.1.2 changes some defaults (unit-length embeddings, `logit_bias` applied); see the [Release Notes](https://ml.cab/juno-documentation/release-notes/). What Juno does
not do yet is listed in [Known Limitations](https://ml.cab/juno-documentation/known-limitations/).

## 2. How to use

### 2.1 JVM Integration

Add the BOM from Maven Central at version `0.1.2`:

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

Single-JVM quickstart with `juno-cookbook` [LocalChat](https://github.com/ml-cab/juno-cookbook/blob/main/local-chat/src/main/java/cab/ml/juno/cookbook/LocalChat.java):

```java
lc = LocalChat.builder(Path.of(MODEL_PATH)).nodeCount(1).useGpu(false)
        .samplingParams(SamplingParams.defaults().withMaxTokens(64).withTemperature(0.7f)).build();

String reply = lc.chat("Hello, how are you?");
```

Full API and streaming examples: [1.3 Quickstart: JVM Embedding](https://ml.cab/juno-documentation/quickstart-jvm-embedding/)
and [4.6 Programmatic API](https://ml.cab/juno-documentation/programmatic-api/).
Cookbook: [juno-cookbook](https://github.com/ml-cab/juno-cookbook/tree/main) (in-process chat, LoRA tuning,
a Spring Boot proxy, an adapter router, private retrieval-augmented answers, ticket triage), described in [Part 14. Cookbook](https://ml.cab/juno-documentation/cookbook/).

### 2.2 Local player and LoRA

Build from source and run a local interactive console:

```bash
git clone https://github.com/ml-cab/juno.git && cd juno
mvn clean package -DskipTests
```

Run the interactive console. `--hf` downloads a GGUF from the Hugging Face Hub into
`~/.cache/juno/models/` (`JUNO_MODELS_DIR` moves it); an interrupted download resumes, and a cached file is
reused on the next run. Juno's own pinned models (TinyLlama, moondream2) are fetched and verified by the
[model store](https://ml.cab/juno-documentation/model-store/), from Java or over REST.

Linux / macOS:

```
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M
```

or Windows:

```
juno.bat local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M
```

A local `.gguf` or `.llamafile` is loaded with `--model-path` instead:

```
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

REST API beside the console, on the port given by `--api-port`:

```
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M --api-port 8080
```

LoRA training is a separate console mode:

```
./juno lora --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M
```

Merge a trained adapter into a stand-alone GGUF:

```
./juno merge --model-path models/...
```

Write a quantized copy of an F32, F16 or BF16 GGUF in Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K
or Q2_K ([Commands](https://ml.cab/juno-documentation/commands/)):

```
./juno quantize --model-path models/model-f16.gguf --type Q4_K
```

Import a GGUF LoRA adapter into Juno's `.lora` format, or play back one or more adapters at once:

```
./juno lora-import --gguf adapter.gguf --out adapter.lora
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M --lora-play adapter.lora:0.5,other.lora:1.0
```

Or load several adapters and let each request name its own (`x_juno_loras` on chat completions):

```
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M --api-port 8080 \
  --lora-serve billing=billing.lora,tone=tone.lora:0.5
```

![Juno local console running TinyLlama-1.1B, with CPU and memory usage shown alongside](assets/juno-local-demo.gif)

See [1.2 Quickstart: Local](https://ml.cab/juno-documentation/quickstart-local/),
[3.9 Models: Hugging Face, Chat Templates, Inspection](https://ml.cab/juno-documentation/models-and-templates/),
[Part 3. CLI Reference](https://ml.cab/juno-documentation/commands/),
[4.3 Training Guide](https://ml.cab/juno-documentation/training-guide/),
[4.4 Inference with a Trained Adapter](https://ml.cab/juno-documentation/inference-with-adapter/),
and [4.5 Merging Adapters](https://ml.cab/juno-documentation/merging-adapters/).

### 2.3 On-prem and cloud orchestration

`./juno cluster` forks node JVMs on one host and connects them over gRPC:

```
./juno cluster --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q4_K_M
```

Across hosts, run `juno-master` as the coordinator and `juno-node` on each worker over gRPC. AWS
automation scripts are provided in the [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository under `scripts/aws/`.

See [3.4 Cluster Mode](https://ml.cab/juno-documentation/cluster-mode/),
[6.1 On-Prem Cluster](https://ml.cab/juno-documentation/on-prem-cluster/)
and [6.2 AWS Deployment](https://ml.cab/juno-documentation/aws-deployment/).

## 3. Modules

| Module | Role |
|---|---|
| `juno-bom` | Maven BOM. aligned versions for all `cab.ml` artifacts |
| `api` | OpenAPI spec, protobuf/gRPC contracts |
| `registry` | Shard planning, model registry |
| `coordinator` | Scheduler, generation loop, REST |
| `node` | Transformer handlers, GGUF, GPU matmul (CUDA + ROCm via Panama FFI) |
| `lora` | Adapter tensors, optimizer |
| `vision` | Image-to-text: CLIP/SigLIP encoder and the vision request path |
| `kvcache` | Dense and paged KV, KV codecs |
| `tokenizer`, `sampler`, `health`, `metrics` | Shared infrastructure |
| `juno-player` | CLI REPL and cluster harness |
| `juno-node`, `juno-master` | Shaded deploy jars |

Architecture and design decisions: [Part 2. Architecture](https://ml.cab/juno-documentation/overview/).
Full module map: [2.6 Module Map](https://ml.cab/juno-documentation/module-map/).

## 4. Documentation

Full documentation reference: **[ml.cab/juno-documentation](https://ml.cab/juno-documentation)**

| Topic | Page |
|---|---|
| Requirements | [1.1 Requirements](https://ml.cab/juno-documentation/requirements/) |
| Quickstart: Local | [1.2 Quickstart: Local Player](https://ml.cab/juno-documentation/quickstart-local/) |
| Quickstart: JVM | [1.3 Quickstart: JVM Embedding](https://ml.cab/juno-documentation/quickstart-jvm-embedding/) |
| Supported models | [1.4 Supported Models](https://ml.cab/juno-documentation/supported-models/) |
| Model store | [3.11 Model Store](https://ml.cab/juno-documentation/model-store/) |
| Architecture | [2.1 Overview](https://ml.cab/juno-documentation/overview/) |
| CLI flags | [3.2 Flags](https://ml.cab/juno-documentation/flags/) |
| Serving and tuning | [Part 13](https://ml.cab/juno-documentation/schedules-and-batching/) |
| Known limitations | [13.9 Known Limitations](https://ml.cab/juno-documentation/known-limitations/) |
| LoRA training | [4.3 Training Guide](https://ml.cab/juno-documentation/training-guide/) |
| REST API | [5.2 OpenAI-Compatible API](https://ml.cab/juno-documentation/openai-compatible-api/) |
| Vision | [12.1 Overview](https://ml.cab/juno-documentation/overview-1/) |
| On-prem cluster | [6.1 On-Prem Cluster](https://ml.cab/juno-documentation/on-prem-cluster/) |
| AWS deployment | [6.2 AWS Deployment](https://ml.cab/juno-documentation/aws-deployment/) |
| Windows | [6.3 Windows Notes](https://ml.cab/juno-documentation/windows/) |
| Performance | [7.2 Performance Methodology](https://ml.cab/juno-documentation/performance-methodology/) |
| Contributing | [10.1 Contributing](https://ml.cab/juno-documentation/contributing/) |
| Legal | [9.1 License and Patents](https://ml.cab/juno-documentation/license-and-patents/) |
| Security | [10.3 Security Policy](https://ml.cab/juno-documentation/security-policy/) |
| Release notes | [11.1 Release Notes](https://ml.cab/juno-documentation/release-notes/) |
| Changelog | [11.2 Changelog](https://ml.cab/juno-documentation/changelog/) |
| Cookbook | [14.1 Cookbook](https://ml.cab/juno-documentation/cookbook/) |

---

## Requirements

JDK 25+, Maven 3.8+. GPU nodes (Linux): CUDA 12.x + NVIDIA driver or ROCm 6+ + AMD driver. CPU-only
inference requires neither.

Windows: `juno.bat` at the project root requires JDK 25+ on `PATH` or `JAVA_HOME` set; on Windows
Juno runs on the CPU. See
[6.3 Windows](https://ml.cab/juno-documentation/windows/).

Full requirements: [1.1 Requirements](https://ml.cab/juno-documentation/requirements/).

## License

Apache 2.0. See [LICENSE](LICENSE).
