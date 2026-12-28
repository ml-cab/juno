(ch-3-8)=
# 3.8. Diagnostics and Tracing

Without `--verbose`, LoRA training prints a single-line progress bar
(`pass N . loss . bar . % . ETA`). Percent is loss progress from the pass-2 baseline toward the
loss target, not `pass/max-iters`. Pass `--verbose` / `-v` for full `[TRACE]` output:

| Line | What it tells you |
|------|-------------------|
| `[TRACE] model type (chat template key) : tinyllama` | Whether the template matches the model |
| `[train-qa] iter=N loss=...` | Per-pass loss during training |
| `[TRACE] inference model type: tinyllama` | Template key at inference; must match training |

If the template key at training and inference differ, the model will not recall trained facts.
Rename the model file to include the architecture keyword (`tinyllama`, `llama-3`, `mistral`,
`phi3`, `qwen3`) so `ChatModelType.fromPath()` picks the matching chat template. Qwen2/2.5 use
ChatML; Qwen3 training uses the empty `<think>` block. LoRA training supports those dense
architectures via `LoraTrainingHandlerFactory`; Gemma, Qwen3-MoE, and Qwen3.5 LoRA remain
unsupported.

If the loaded GGUF carries an embedded `tokenizer.chat_template`, `juno lora` prints a one-line
notice that it is ignored: LoRA training and `--lora-play` always use the named template, so that
train-time and inference-time formatting stay identical (see [Chapter 3.9](#ch-3-9)).

## Startup decisions and fallbacks

Inference modes say once, at startup or at the first request that meets it, every decision that
changes what runs where. Each of these is a line to look for before reporting a slow run:

| Line (shortened) | Meaning |
|---|---|
| `heap=... derived from model size` | The launcher chose the heap; pass `--heap` to override |
| `CPU quantized matmul: ...` / `CPU integer kernels: 256-bit lanes (host preferred 256-bit); native AVX-VNNI kernels` | Which CPU kernels run: the Java kernels' width, then the native level or why there is none ([Chapter 13.7](#ch-13-7)) |
| `weights expanded to FP16 on the CUDA device, 2.0 bytes per weight: ...` | The named formats have no packed kernel (or the backend has none), so they take more memory on the GPU than in the file ([Chapter 2.4](#ch-2-4)) |
| `weight upload budget ... MiB for N of M layers` | What the weights will take on the GPU, stated before the upload starts |
| `stopping GPU upload at global layer N to keep ... MiB free for the forward pass` | `--gpu-layers auto` placed the remaining layers on the CPU |
| `output projection stays on the CPU to keep ... MiB free for the forward pass` | Every layer fit under `--gpu-layers auto`, the output projection beside them did not |
| `out of device memory growing the attention KV mirror - attention continues on the CPU` | A conversation outgrew the device's room; consider a lower `--gpu-layers` |
| `out of device memory in a resident-weight matmul` / `in the prefill-window device region` | That piece of work ran on the host instead |
| A warning naming `--gpu-attention`, `--gpu-residency`, `--mmq` or `--gpu-layers` | The flag does not reach this model or backend (Phi-2, Qwen3-MoE, ROCm, CPU) |
| A warning naming `--cache-type-k q4_0` | 4-bit keys cost quality on some models; see [Chapter 13.2](#ch-13-2) |
| A note that a batch decodes one request at a time | `--parallel` with `--lora-play` or in a cluster |

`--verbose` (or `--gpu-residency on`, explicitly) adds the reasons a GPU path was declined per
layer or per file.

## See also

- [Chapter 3.5 -- LoRA Mode](#ch-3-5)
- [Chapter 4.7 -- Common Pitfalls](#ch-4-7)
- [Chapter 7.1 -- JFR and Metrics](#ch-7-1)

---

[<- 3.7 Test Mode](#ch-3-7) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.9 Models: Hugging Face, Chat Templates, Inspection ->](#ch-3-9)
