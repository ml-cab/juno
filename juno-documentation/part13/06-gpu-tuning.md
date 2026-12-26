(ch-13-6)=
# 13.6. GPU Tuning

The GPU paths are described in [GPU acceleration](#ch-2-4). This chapter is about choosing their
settings. GPU acceleration here means CUDA on Linux; [ROCm](#rocm) has a narrower set.

## Recommended flags: none

`--gpu-layers`, `--mmq`, `--gpu-attention` and `--gpu-residency` all default to `auto`, which is
the fast configuration:

```
--gpu-layers auto --mmq auto --gpu-attention auto --gpu-residency auto   # the defaults, spelled out
```

`auto` never forces a path that cannot run. Where a setting cannot take effect (the Phi-2 and
Qwen3-MoE handlers, a backend other than CUDA, `--lora-play`) the launch carries on without it; an
explicit `on` also says so on the console at startup. Pass `off` to one of them to opt out, for
example for a CPU-parity baseline or to find which setting a problem follows.

| Setting | What `auto` does | Why you would change it |
|---|---|---|
| `--gpu-layers` | Uploads layers until the memory left would not hold the forward pass's buffers | A model larger than the card: choose the split yourself. `0` keeps every layer on the CPU |
| `--mmq` | Keeps Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the device when the CUDA kernels load | `off` for an FP16-weight comparison run, a debugging baseline: it takes 2 bytes per weight on the device |
| `--gpu-attention` | Runs attention on the device over a copy of the KV | `off` for output identical to the CPU path, or to save the KV copy's memory |
| `--gpu-residency` | Runs whole decode layers on the device | `off` to compare against the op-at-a-time path |

## Coverage by model family

| Family | Layers | Packed weights | Attention | Decode region | Prefill region |
|---|---|---|---|---|---|
| LLaMA, Mistral, TinyLlama | Yes | Yes | Yes | Yes | Yes |
| Qwen2 / Qwen2.5 | Yes | Yes | Yes | Yes (biases on the device) | Yes |
| Phi-3 / Phi-3.5 | Yes | Yes | Yes | Yes (LongRoPE on the device) | Yes |
| Qwen3 | Yes | Yes | Yes | Yes (per-head norms on the device) | Yes; YaRN-scaled files rotate on the host |
| Phi-2, Qwen3-MoE | No: CPU on any backend | | | | |

Vision models follow their text backbone: LLaVA and llava-phi-3-mini get the paths above, moondream2
(Phi-2) runs on the CPU. Per layer, a layer whose weights are not packed on the device
keeps the op-at-a-time path for the parts it cannot run.

## Device memory with `--gpu-layers auto`

Weight upload is not the only thing that allocates on the GPU: the forward pass needs a prefill
window's buffers and each request's attention KV copy, allocated at the first real request. So
`auto` stops uploading while enough memory is still free for them: the narrowest prefill window
(64 rows) with a margin, one request's KV copy grown to 512 positions on the GPU layers, and
64 MiB the driver reports free but will not hand out. Before the first layer goes up, the log
(`--verbose`) states what the upload will take, and then where it stopped:

```
Llama: weight upload budget 348 MiB for 3 of 16 layers; 440 MiB free, 81 MiB kept for the forward pass
Llama: stopping GPU upload at global layer 3 to keep 81 MiB free for the forward pass - remainder on CPU
```

The budget counts every matrix at its size on the device, so a file whose format is expanded to FP16
([Chapter 2.4](#ch-2-4)) is counted at 2 bytes per weight, not at its file size. The output
projection goes up last and by the same rule: when it would use the memory kept back, it stays on
the CPU and the log says so. A card without room for one layer beside the reserve takes none.

On a card comfortably larger than the model this changes nothing. When the model is close to or
larger than the card, it trades one weight layer for a GPU path that holds; pass `--gpu-layers`
explicitly to choose the other side of the trade.

If device memory still runs short (a conversation longer than 512 positions, or several concurrent
requests each with its own KV copy), the affected work moves to the CPU, which holds the same
history, and the log says so once:

```
Llama: out of device memory growing the attention KV mirror - attention continues on the CPU, which holds the same history.
```

This is a fallback, not a target. A run that logs it spends time on the CPU it could spend on the
GPU: set `--gpu-layers` lower, pass `--gpu-attention off`, use a quantized KV
(`--cache-type-k q8_0 --cache-type-v q8_0`, which shrinks the device copy too), or use a smaller
model. The same applies to the two other fallback lines, for a resident-weight matmul and for the
prefill region.

Several Juno processes can share one GPU (the nodes of a tensor-parallel cluster on one machine):
each stops uploading when the memory left reaches its reserve, and the small working buffers of
decode matmuls are allocated with the weights, so generation itself allocates nothing new.

## Output differences against the CPU path

GPU attention reads an FP16 (or `q8_0`/`q4_0`) copy of the KV, and the device norms sum in a
different order. Greedy output therefore starts identical to `--gpu-attention off` and can part
from it after some tokens; the first token is the same. This is the same class of trade-off as
any reduced-precision path. For a bit-identical CPU-parity baseline pass `--gpu-attention off`.

On a GPU, a prefill window of more than eight positions runs a different kernel from a narrower
one, so where the windows fall can change the last bits of a position's values. Sharing prompts
across requests moves the windows ([Chapter 13.2](#ch-13-2)); `--prefill-batch 1` removes the
effect.

## Long prompts and display GPUs

A long prefill window's attention and packed matmuls run as several bounded kernel launches, so
no single launch runs long enough to trip a display driver's watchdog, which resets the device and
ends the request. The split does not change the result.

## Comparison switches

`JUNO_PREFILL_REGION=off` keeps every prefill window on the op-at-a-time path and
`JUNO_BATCH_DECODE_REGION=off` keeps batched decode on the host-driven path; both are forwarded to
cluster nodes. They exist to compare against, not to run with.

(rocm)=
## ROCm

On AMD GPUs the weights are resident on the device as FP16 and multiplied by rocBLAS; attention
and the operations between matmuls run on the CPU. `--mmq`, `--gpu-attention` and
`--gpu-residency` have no ROCm implementation. GPU attention prints a startup warning on ROCm
whether it was asked for with `on` or left at `auto`; the others warn when asked for with `on`.
Each run continues without the missing path.

## LoRA

LoRA training ignores `--mmq` and `--gpu-attention` (it has its own GPU path, see
[Chapter 4.3](#ch-4-3)). `--lora-play` holds the weights as plain inference does (packed, or FP16
without a packed kernel), but runs attention on the CPU and does not use the decode region.

## See also

- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 13.2 -- KV Cache](#ch-13-2)
- [Chapter 3.8 -- Diagnostics and Tracing](#ch-3-8)

---

[<- 13.5 Structured Output and Tools](#ch-13-5) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.7 CPU Tuning ->](#ch-13-7)
