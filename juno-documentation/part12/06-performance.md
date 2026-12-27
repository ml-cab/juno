(ch-12-6)=
# 12.6. Performance

## Why vision requests are prefill-heavy

A vision request pushes 576 or more CLIP/SigLIP patch tokens through the transformer before any
text token is generated, on top of whatever the chat template and question add. Prefilling that
many tokens one position at a time, the original implementation, meant paying a full
32-layer forward pass per token, dominated by the same ~7 weight matrices per layer read from
memory once per token instead of once per prompt. Long text-only prompts hit the identical wall;
vision requests were simply the workload that made it visible first, since 576+ tokens of
guaranteed prefill is far larger than a typical chat prompt.

## Batched prefill (shipped)

The sequential per-position prefill loop was replaced with genuine batched matrix-matrix (GEMM)
execution across all new prompt tokens for a request, gated behind `--prefill single|batched`,
defaulting to `batched`. `PrefillMode` lives in the `coordinator` module alongside
`GenerationLoop`, which is the only class that reads it.

```mermaid
flowchart LR
    GL["GenerationLoop"] -->|"PrefillMode.BATCHED (default)"| Batch["pipeline.prefillBatch(kvKey, window, startPos)\none windowed BatchForwardRequest"]
    GL -->|"PrefillMode.SINGLE"| Single["today's per-position loop, kept verbatim\nescape hatch for bisection / comparison"]
    Batch --> FPH["ForwardPassHandler.forwardBatch()"]
    FPH -->|"LlamaTransformerHandler,\nPhi3TransformerHandler,\nVisionAwareForwardPassHandler"| Real["real batched-GEMM override"]
    FPH -->|"handler with no override"| Default["default: loops today's forward() once per token,\nzero behavior change"]
```

`VisionAwareForwardPassHandler.forwardBatch()` is the direct fix for the original multi-minute
vision-request stall: it builds the full window's activation matrix, image-token rows from the
registered patch table, text-token rows via `embedToken()`, in one pass, then hands the whole
window to the wrapped text handler's `forwardBatch()` rather than looping one forward pass per
patch token. See [Chapter 12.4](#ch-12-4) for the surrounding request pipeline.

`--prefill single` remains available as a byte-for-byte fallback to the pre-batching behavior,
useful for bisecting a regression or comparing against an older baseline, without a rebuild. See
[Chapter 3.2](#ch-3-2) for the flag's full CLI reference entry.

### Where the speedup shows up

| Path | Effect of `--prefill batched` |
|---|---|
| GPU (CUDA) | Large: a window of more than eight positions runs each layer as one device region over packed weights ([GPU acceleration](#ch-2-4)) |
| GPU (ROCm) | Many sequential matmul launches collapse into one batched GEMM per weight |
| CPU, quantized weights (Q4_K, Q5_K, Q6_K, Q8_0) | Real: the cache-blocked integer GEMM unpacks each weight block once per tile of prompt rows instead of once per row ([CPU tuning](#ch-13-7)) |
| CPU, float32 weights | Real: weight-stationary blocking reuses each weight row across the window |

An earlier version of the batched path allocated a large temporary buffer per prefill call,
released all at once, which caused GC pauses that inflated decode-tail latency. A single reusable
`BatchWorkspace` per `runLayersBatch` call, with allocation-free inner loops writing into it,
removed that.

## CPU kernels for vision

The quantized CPU matmuls, vision included, run the integer kernels by default, native or on the
JDK Vector API; there is no separate flag for vision. See [CPU tuning](#ch-13-7) for the kernels, their
lane width, and the `--threads` pool.

## Measuring a vision request

Use the standard JFR workflow ([Chapter 7.1](#ch-7-1)) with `--jfr`:

```bash
./juno local --model-path ../models/llava-v1.5-7b-Q4_K_M.gguf \
             --mmproj-path ../models/mmproj-model-f16.gguf \
             --nodes 1 --api-port 8081 --jfr 10m
```

`juno.ForwardPass.prefill.count` and `juno.ForwardPass.prefill.p95_ms` isolate prefill cost from
decode cost in the resulting metrics; a healthy batched run shows `prefill.count` near zero,
since a single windowed call replaces what used to be one `ForwardPass` event per prefilled
token, while `juno.MatVec.count` and `juno.MatVec.duration.total_ms` show whether the underlying
matmul work itself changed. See [Chapter 12.5](#ch-12-5) for how this same JFR technique was used
to trace vision-specific hangs, as distinct from the throughput measurement here.

## See also

- [Chapter 7.1 -- JFR and Metrics](#ch-7-1)
- [Chapter 7.2 -- Performance Methodology](#ch-7-2)
- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 3.2 -- Flags](#ch-3-2)

---

[<- 12.5 Known Issues and Fixes](#ch-12-5) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [12.7 Testing ->](#ch-12-7)