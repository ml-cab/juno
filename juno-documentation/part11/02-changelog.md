(ch-11-2)=
# 11.2. Changelog

This chapter is a curated summary of how Juno was built, release by release. The complete
engineering log, one entry per development session with the tests and measurements behind each
change, is [`CHANGELOG.md`](https://github.com/ml-cab/juno/blob/main/CHANGELOG.md) in the
repository. What a release means for a user, including behaviour changes on upgrade, is in the
[Release notes](#ch-11-1).

## 0.1.2 (sessions 53 to 153)

**Vision.** `gguf-info` and Phi-2 support; llamafiles as vision archives; the LLaVA projector,
SigLIP normalization and post-LayerNorm, GELU variants and EXIF orientation fixed against real
photographs; batched vision prefill; the moondream2 Q5_K prefill hang removed.

**GPU, in order.** Partial layer offload; batched decode on every handler family; microbatched
prefill and a batched FP16 prefill GEMM; packed Q4_K weights, then an integer dot product over
them, then a tiled integer GEMM for prefill over Q4_K/Q5_K/Q6_K; GPU attention, rewritten as a
streaming online-softmax kernel; the decode region, grown from norm and projections to the whole
layer, then extended to Phi-3, Qwen3 and Qwen2; prefill windows on the device; the fused gate/up
launch and a wider attention block for decode; quantized device KV. Two experiments were measured
and dropped: CUDA graph replay, and moving single small operations to the GPU without keeping
activations there.

**CPU.** Integer kernels over 8-bit activations, cache-blocked prefill, a persistent `--threads`
pool, and per-token allocation reduced to a small fraction; a JIT boxing problem in the prefill
kernels found by a hardware-kit reference run and removed.

**Serving.** Quantized KV types, then paged KV with a dual dense/paged path in every handler;
continuous batching and mixed chunked prefill; static batch collection windows; OpenAI `stop`,
`seed`, `presence_penalty`, grammars and JSON Schema, tools, embeddings; GGUF chat templates and
`--hf`; speculative decoding; context shifting and sliding-window attention; shared prompts across
requests with copy-on-write pages and idle-page reclaim; host KV as half floats grown to the
request's length; sessions saved and restored over REST.

**Correctness.** Unverified architectures and pre-tokenizers refused at load; replies cut at turn
markers; KV released on failed requests; defects in batched prefix reuse, speculative KV writes,
device KV mirror replacement, Phi-3.5 RoPE factors, GPU attention concurrency and Qwen2 LoRA KV
found by live checks and benchmarks and fixed. `./juno test` grew from 8 to 12 checks.

**Measurement.** One JFR settings file for every recording; per-operation, prefill-window and
device copy/kernel spans; GC and allocation figures in the metrics report; a benchmark harness
with separate prefill and generation lanes, warm repetitions, prompt-token parity, in-window GPU
clocks and a `NOISY` verdict; the hardware validation kit, now in
[`juno-test-kit`](https://github.com/ml-cab/juno-test-kit).

**LoRA.** Multi-adapter playback with scales, GGUF-LoRA import, packed weights under playback,
GPU training fixes on 8 GB cards.

## 0.1.1 (sessions 35 to 52)

LoRA fine-tuning made complete and fast: projection targets, token-weighted accumulation and
clipping; AdamW, schedules, dropout, validation and LoRA+; rsLoRA, Kaiming initialization,
checkpoint v2 and DoRA; QA-LoRA and quantized merge policies; LoRA JFR metrics; training for
Qwen2, Phi-3 and dense Qwen3; train-file scheduling and corpus caps; the GPU training path with
resident frozen weights, microbatched GEMM and an out-of-memory fallback ladder;
`/train-file-qa` and its REST endpoint. Also: the documentation site, the EU AI Act disclosure on
outputs, and Windows parity for the API, playback and merge.

## 0.1.0 (sessions 1 to 34)

The engine: GGUF reading, the LLaMA-family transformer, pipeline- and tensor-parallel clusters over
gRPC, CUDA and ROCm through Panama FFI, the OpenAI-compatible REST API, the in-process `local`
mode, LoRA training and merge, JFR instrumentation, the health monitor, AWS deployment scripts,
and the Maven BOM.

---

[<- 11.1 Release Notes](#ch-11-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [12.1 Overview ->](#ch-12-1)
