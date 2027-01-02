(ch-1-4)=
# 1.4. Supported Models

Juno loads GGUF files (and llamafiles, which wrap a GGUF). Every weight format below runs on the CPU and on
the GPU:

| Format | CPU kernels ([Chapter 13.7](#ch-13-7)) | CUDA ([Chapter 2.4](#ch-2-4)) | Written by `./juno quantize` |
|---|---|---|---|
| F32, F16, BF16 | float | FP16 on the device | (the formats it reads) |
| Q8_0, Q4_K, Q5_K, Q6_K | integer (8-bit activations) | packed (`--mmq`) | yes |
| Q2_K, Q3_K, Q4_0 | float-activation | packed (`--mmq`) | yes |
| Q4_1, Q5_0, Q5_1 | float-activation | expanded to FP16 at upload | yes |
| IQ4_NL | float-activation | packed (`--mmq`) | no |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS | float-activation | expanded to FP16 at upload | no |

The integer kernels quantize the activation row to 8 bits once and multiply in integers; the float-activation
kernels decode each weight row to floats, then multiply. A tensor of any other type stops the load with an error
naming its GGUF tensor type number; `./juno gguf-info` lists such tensors as
`UNKNOWN (unsupported by this reader)` ([Chapter 3.9](#ch-3-9)). [`./juno quantize`](#quantize-command) writes a
quantized copy of an F32, F16 or BF16 file in any format marked yes. A GPU holds
F32 and BF16 weights in FP16, so a file with a weight beyond 65504, the largest FP16 value, is refused
with an error that points to `--cpu`.

## Architecture support matrix

Every model file is checked before anything is loaded. Its `general.architecture` must name a
verified handler, and the pre-tokenizer a byte-level BPE vocabulary declares must be one Juno implements
(see [Chapter 3.9](#ch-3-9), which also says what happens to a file that declares none). A file that fails either check is refused with one `ERROR:` line and exit
status 1, in local, cluster and LoRA modes alike; cluster mode refuses before it starts any node.
Juno does not load a file whose layers it would compute wrongly.

| Model family | `general.architecture` | Handler | CPU | CUDA GPU | LoRA train / play |
|---|---|---|---|---|---|
| LLaMA 2 / 3, TinyLlama, Mistral | `llama`, `mistral`, `tinyllama` | `LlamaTransformerHandler` | Yes | Full: packed weights, GPU attention, device-resident decode and prefill | Yes |
| Qwen 2 / 2.5 | `qwen2`, `qwen2.5` | `LlamaTransformerHandler` (+ Q/K/V bias, split-half RoPE) | Yes | Full | Yes |
| DeepSeek-R1-Distill-Qwen | `qwen2`, pre-tokenizer `deepseek-r1-qwen` | `LlamaTransformerHandler`, as Qwen 2.5 | Yes | Full | Yes |
| Phi-3 / Phi-3.5 | `phi3` | `Phi3TransformerHandler` | Yes | Full | Yes |
| Qwen3 (dense) | `qwen3` | `Qwen3TransformerHandler` | Yes | Full; a file with YaRN-scaled RoPE rotates on the host | Yes |
| Qwen3-MoE | `qwen3moe` | `Qwen3MoeTransformerHandler` | Yes | No: every matmul and attention run on the CPU on any backend | No |
| Phi-2 | `phi2` | `Phi2TransformerHandler` | Yes | No: CPU on any backend (moondream2's text backbone) | No |
| BERT embedding models (bge-small, all-MiniLM) | `bert` | `BertEncoderHandler` (text encoder) | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| Rerankers (bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v2-base-multilingual; ms-marco-MiniLM-L6/L12-v2 with their published `model.safetensors` beside the file) | `bert` with a classification head | `BertEncoderHandler` + `RerankHead`, or + `PooledRerankHead` (cross-encoder) | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| Qwen3-Reranker (decoder reranker) | `qwen3` with rank pooling and a yes/no head | `Qwen3TransformerHandler` + `DecoderRerankScorer` | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| gte-multilingual-reranker-base | `new` (GTE, rotary positions) with a classification head | `GteEncoderHandler` + `RerankHead` (cross-encoder) | Yes; the public file's rotary metadata is corrected at load (`--ggufRopeFix`) | No: CPU only; `--gpu-layers` prints a notice | No |
| gte-reranker-modernbert-base | `modern-bert` (local and global attention) with a classification head | `ModernBertEncoderHandler` + `ModernBertRerankHead` (cross-encoder) | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| jina-reranker-v1 (tiny, turbo) | `jina-bert-v2` (ALiBi) with a one-output classifier | `JinaBertEncoderHandler` + `PooledRerankHead` (cross-encoder; the pooler from the published `model.safetensors` beside the file) | Yes, with that file | No: CPU only; `--gpu-layers` prints a notice | No |
| nomic-embed-text | `nomic-bert` | `NomicBertEncoderHandler` (text encoder) | Yes | No: CPU only | No |
| DeepSeek V2, V3 and R1 (MLA attention, DeepSeekMoE) | `deepseek2` | | **Refused at load** | | |
| Gemma, Qwen3.5, anything else | | | **Refused at load** | | |

A GPU launch of a model whose handler stays on the CPU prints a startup warning saying so.
"Full" CUDA support is what [GPU acceleration](#ch-2-4) describes; the AMD (ROCm) backend runs the
weight matmuls on the GPU and attention on the CPU for the same families.

**Context length.** A request's prompt plus generated tokens can reach 32,768 positions. A Phi-3
file that carries both `rope_factors_short` and `rope_factors_long` (Phi-3.5-mini, the Phi-3 128k
variants) is limited to its original training context, 4,096 tokens on Phi-3.5-mini; a sequence
reaching the limit fails with an error naming it, unless context shifting is on. Sliding-window
attention is applied exactly where the file declares it. See [Context length](#ch-13-3).

**Embedding models** (`bert`, `nomic-bert`) generate no text: `./juno local` serves them on
`POST /v1/embeddings` and an embed console, and every surface that generates text refuses them at startup.
**Rerankers** are served the same way on `POST /v1/rerank` and a rerank console ([Chapter 5.6](#ch-5-6)).
See [Chapter 5.5](#ch-5-5).

**Vision models** are covered in [Part 12](#ch-12-1): LLaVA-1.5/1.6 and llava-phi-3-mini run on
the LLaMA and Phi-3 handlers above, moondream2 on Phi-2.

## Heap sizing

By default Juno maps a model's weights from the file ([`--mmap-weights`](#ch-3-2)): they live in
the operating system's file cache and count against neither the Java heap nor the JVM's
direct-memory limit. With `--mmap-weights off` the weights are read into memory outside the Java
heap, and that memory counts against the direct-memory limit, which equals `-Xmx` unless set: a
model then only opens if it fits in `-Xmx`. Every command that loads a model sizes the heap from the
model file unless you choose a value: file size x1.5 plus 2 GiB, clamped to 4g..48g. The launcher
prints what it picked:

```
heap=30g derived from model size (override with --heap SIZE or HEAP=SIZE)
```

An explicit `--heap` or the `HEAP` environment variable always wins. The formula does not consult
how much memory the host has. When the model is fetched with `--hf` there is no file to measure at
launch and the heap falls back to `4g`; pass `--heap` for a large repository model.

## See also

- [Chapter 2.3 -- Handler Routing](#ch-2-3)
- [Chapter 1.1 -- Requirements](#ch-1-1)
- [Chapter 4.2 -- Architecture Support](#ch-4-2)

---

[<- 1.3 Quickstart: JVM Embedding](#ch-1-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [2.1 Overview ->](#ch-2-1)
