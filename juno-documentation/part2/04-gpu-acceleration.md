(ch-2-4)=
# 2.4. GPU Acceleration

Juno supports two GPU backends through Panama FFI (`java.lang.foreign.Linker` and
`SymbolLookup`); no JNI wrapper library is used. This page describes how the GPU paths are built.
For the flags that select them and how to choose values, see [GPU tuning](#ch-13-6).

## Backends

**NVIDIA (CUDA 12.x, Linux).** `CudaBindings` resolves `libcudart.so.12` and `libcublas.so.12`.
Besides cuBLAS, Juno launches its own kernels, shipped as precompiled PTX: the packed-weight
matrix-vector and matrix-matrix kernels, the attention kernel, and the elementwise kernels of the
device-resident layer regions described below. All of the GPU paths on this page are CUDA paths.

**AMD (ROCm 6+, Linux).** `RocmBindings` resolves `libamdhip64.so` and `librocblas.so`.
`RocmMatVec` keeps weights on the device as FP16 and multiplies through `rocblas_sgemv` /
`rocblas_hssgemv_strided_batched` and the batched GEMM. Attention, the packed-weight kernels and
the device-resident regions have no ROCm implementation yet: on ROCm, attention and the
operations between matmuls run on the CPU. A launch that asks for a CUDA-only path on ROCm prints a
startup warning and continues without it. Tested on AMD Radeon RX 7900 XT (gfx1100).

Both backends implement the sealed `GpuMatVec` interface, and handlers depend on `GpuMatVec`, not
a vendor class.

## Backend selection

```{mermaid}
flowchart TD
    Start["JVM startup"]
    Override["juno.gpu.backend=cuda|rocm|auto OR JUNO_USE_GPU=false OR --cpu"]
    CheckCUDA{{"CUDA available?"}}
    CheckROCm{{"ROCm available?"}}
    UseCUDA["CudaMatVec + CUDA kernels"]
    UseROCm["RocmMatVec"]
    UseCPU["CpuMatVec (integer kernels)"]

    Start --> Override
    Override --> CheckCUDA
    CheckCUDA -->|"Yes"| UseCUDA
    CheckCUDA -->|"No"| CheckROCm
    CheckROCm -->|"Yes"| UseROCm
    CheckROCm -->|"No"| UseCPU
```

Pass `--cpu` or `JUNO_USE_GPU=false` to force the CPU. Cluster coordinators always stay CPU-only;
each node JVM owns its own GPU context.

## What runs on the GPU

The CUDA path is built up in layers. Each one is on by default (`auto`) where it applies, and each
has a flag that turns it off for comparison.

```mermaid
flowchart TB
    W["Weight residency: --gpu-layers (how many layers live on the device)"]
    P["Packed weights: --mmq (Q2_K to Q6_K, Q8_0, Q4_0, IQ4_NL stay packed; integer-dot kernels)"]
    A["GPU attention: --gpu-attention (device copy of the KV; streaming online softmax)"]
    D["Decode region: --gpu-residency (a whole layer runs on the device per decoded token)"]
    F["Prefill region (prefill windows of more than 8 positions run each layer on the device)"]
    W --> P --> A --> D
    P --> F
    A --> F
```

**Weight residency (`--gpu-layers`).** Transformer layers are uploaded to the device until the
count is reached or, under `auto`, until the memory still free would not hold the forward pass's
own buffers: the narrowest prefill window, one request's attention KV copy grown to 512 positions,
and a driver margin. The remaining layers run on the CPU. Each layer, and the output projection
after them, is counted at the size it takes on the device, read from the file's header before
anything is uploaded. The log states that budget first, and names the layer and the reserve when the
upload stops.

**Packed weights (`--mmq`).** Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 and IQ4_NL weights stay on
the device in their GGUF block layout instead of being expanded to FP16 (Q3_K, Q6_K, Q8_0, Q4_0 and
IQ4_NL blocks get a few pad bytes each, so every load is aligned). Decode multiplies them with an
integer dot-product kernel over an 8-bit copy of the activation (IQ4_NL's 4-bit codes are looked up
in its table of 16 values first); prefill windows wider than 8 rows use a tiled integer GEMM over the
same packed blocks. A matrix stays packed only when its row length is a multiple of 256 weights,
which every K-quant row is; a Q8_0, Q4_0 or IQ4_NL matrix with shorter rows, and every Q4_1, Q5_0,
Q5_1 and other IQ matrix, is expanded to FP16. LoRA training ignores `--mmq` (its frozen weights
stay FP16/FP32).

**Weights without a packed kernel.** An expanded matrix takes 2 bytes per weight on the device for as
long as the model is loaded, whatever it took in the file (4 bytes on the few AMD GPUs whose library
has no FP16 kernels). A Q4_1 model needs about two and a half times its file size, and an IQ1_S one
about five times, so such a file may leave layers on the CPU where a packed file of the same model would
not. Startup says which formats of the file are expanded, on which backend, and why:

```
WARNING: weights expanded to FP16 on the CUDA device, 2.0 bytes per weight: Q4_1 (0.63 bytes per weight in the file), because no packed kernel multiplies the format
```

On ROCm there are no packed kernels, so every quantized format is expanded. If the line appears and
the model does not fit, use a file in one of the packed formats.

`--mmq off` expands every format, and prefill then runs an FP16 GEMM. It is a baseline for
comparing results or finding which setting a problem follows, not a way to run a model that only fits
packed.

**GPU attention (`--gpu-attention`).** Each request has a device copy of its KV cache, in FP16 or
in the `q8_0` / `q4_0` blocks `--cache-type-k/-v` select. The attention kernel streams keys and
values with an online softmax, so its device memory does not grow with the context, and decode
reads the keys in place. The host KV cache stays the source of truth: the device copy can always
be rebuilt from it, and is when it no longer holds a request's whole history.

**Decode region (`--gpu-residency`).** For a single decoded token, a layer runs on the device end
to end: RMS norm, Q/K/V projections, RoPE, the KV append, attention, the output projection, the
residual add, the FFN norm, gate and up (one fused launch), SwiGLU, down and the second residual
add. The layer output stays on the device for the next layer, so a token uploads its residual row
once and downloads K, V and the layer output once per layer. Batched decode (`--parallel` above 1,
the continuous schedule) runs in the same region, row for row. Per-family details: Phi-3 reads its
fused Q/K/V and gate/up tensors in place and runs its extended RoPE on the device; Qwen3 runs its
per-head Q/K norms on the device; Qwen2 adds its Q/K/V biases on the device. A layer whose weights
are not all on the device keeps the op-at-a-time path.

**Prefill region.** A prefill window of more than eight positions runs each layer as one device
region with the residual stream kept on the device between layers; K and V rows are copied
straight into the host KV cache. Long windows are split into several bounded kernel launches so no
single launch runs long enough to trip a display driver's watchdog; the split does not change the
result.

**Numerics.** The decode and prefill regions compute what the op-at-a-time path computes, kernel
for kernel, except that norm sums are taken in another order. GPU attention reads an FP16 (or
quantized) copy of the KV. Greedy output therefore matches the CPU path at first and can part from
it after a number of tokens; pass `--gpu-attention off` for a CPU-parity baseline.

**Running out of device memory** never ends the process. Each piece of work that cannot get device
memory falls back to the CPU and says so once in the log: an attention KV copy that cannot grow,
a prefill region that cannot allocate, a resident-weight matmul. A run that logs these is a run
that should lower `--gpu-layers`.

## Design decisions

**Panama FFI instead of JNI wrappers.** `GpuBindings` is resolved at class-init via `Linker` and
`SymbolLookup`. The resulting `MethodHandle` instances are thread-safe and carry no per-call
boxing once the JIT has compiled the call site. The only requirement is
`--enable-native-access=ALL-UNNAMED`, which the launchers and the `node` module's test
configuration pass.

**Keep weights packed, keep activations on the device.** Moving one operation at a time to the GPU
costs a host round trip per operation, which outweighs the kernel's gain for small operations.
The regions above exist so that a layer, not an operation, is the unit of GPU work.

**Explicit GPU weight lifecycle.** `ForwardPassHandler.releaseGpuResources()` closes every device
buffer. `EmbeddedNodeServer` calls it on shard unload, reload and handler swap, so device memory is
freed without waiting for garbage collection.

## See also

- [Chapter 13.6 -- GPU Tuning](#ch-13-6)
- [Chapter 2.3 -- Handler Routing](#ch-2-3)
- [Chapter 2.5 -- Key Design Decisions](#ch-2-5)

---

[<- 2.3 Handler Routing](#ch-2-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [2.5 Key Design Decisions ->](#ch-2-5)
