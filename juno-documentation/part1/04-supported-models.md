(ch-1-4)=
# 1.4. Supported Models

Juno loads GGUF files (and llamafiles, which wrap a GGUF). Supported weight quantizations: F32,
F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and the importance-quantized
grid and non-linear formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS. Each
runs on the CPU and on the GPU; on CUDA, Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights stay packed on
the device (`--mmq`, [Chapter 2.4](#ch-2-4)) and the others are expanded to FP16 when they are uploaded.
On the CPU the IQ formats run the float-activation kernels: each weight row is decoded to floats,
then multiplied ([Chapter 13.7](#ch-13-7)). A tensor of any other type stops the load with an error
naming its GGUF tensor type number; `./juno gguf-info` lists such tensors as
`UNKNOWN (unsupported by this reader)` ([Chapter 3.9](#ch-3-9)). To quantize an F32, F16 or BF16 file
yourself, use [`./juno quantize`](#quantize-command): it writes Q8_0, Q6_K, Q5_1, Q5_K, Q5_0, Q4_1, Q4_K,
Q4_0, Q3_K and Q2_K.

## Architecture support matrix

Every model file is checked before anything is loaded. Its `general.architecture` must name a
verified handler, and a byte-level BPE vocabulary must declare a pre-tokenizer Juno implements (see
[Chapter 3.9](#ch-3-9)). A file that fails either check is refused with one `ERROR:` line and exit
status 1, in local, cluster and LoRA modes alike; cluster mode refuses before it starts any node.
Juno does not load a file whose layers it would compute wrongly.

| Model family | `general.architecture` | Handler | CPU | CUDA GPU | LoRA train / play |
|---|---|---|---|---|---|
| LLaMA 2 / 3, TinyLlama, Mistral | `llama`, `mistral`, `tinyllama` | `LlamaTransformerHandler` | Yes | Full: packed weights, GPU attention, device-resident decode and prefill | Yes |
| Qwen 2 / 2.5 | `qwen2`, `qwen2.5` | `LlamaTransformerHandler` (+ Q/K/V bias, split-half RoPE) | Yes | Full | Yes |
| Phi-3 / Phi-3.5 | `phi3` | `Phi3TransformerHandler` | Yes | Full | Yes |
| Qwen3 (dense) | `qwen3` | `Qwen3TransformerHandler` | Yes | Full; a file with YaRN-scaled RoPE rotates on the host | Yes |
| Qwen3-MoE | `qwen3moe` | `Qwen3MoeTransformerHandler` | Yes | No: every matmul and attention run on the CPU on any backend | No |
| Phi-2 | `phi2` | `Phi2TransformerHandler` | Yes | No: CPU on any backend (moondream2's text backbone) | No |
| BERT embedding models (bge-small, all-MiniLM) | `bert` | `BertEncoderHandler` (text encoder) | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| Rerankers (bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v2-base-multilingual) | `bert` with a classification head | `BertEncoderHandler` + `RerankHead` (cross-encoder) | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| Qwen3-Reranker (decoder reranker) | `qwen3` with rank pooling and a yes/no head | `Qwen3TransformerHandler` + `DecoderRerankScorer` | Yes | No: CPU only; `--gpu-layers` prints a notice | No |
| nomic-embed-text | `nomic-bert` | `NomicBertEncoderHandler` (text encoder) | Yes | No: CPU only | No |
| Gemma, Qwen3.5, `jina-bert-v2`, anything else | | | **Refused at load** | | |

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
