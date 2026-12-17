(ch-13-7)=
# 13.7. CPU Tuning

## Integer kernels

CPU matmuls over Q4_K, Q5_K, Q6_K and Q8_0 weights quantize the activation row to 8 bits once per
matmul (one float scale per 32 values) and run integer dot products over the packed weights:

| Width | Kernel |
|---|---|
| Decode (one row) | `CpuIntegerKernels`, Vector API lanes |
| Prefill (a window of rows) | `CpuIntegerGemm`, cache-blocked tiles, each weight block unpacked once per tile |
| Decode batch (`--parallel`, continuous) | `CpuIntegerDecodeBatch`, every row bit for bit the single-request result |

The kernels need `--add-modules jdk.incubator.vector`, which the launchers pass. A JVM without it,
for example an embedding application that did not add it, runs the float-activation kernels
instead: same results, lower throughput. `-Djuno.cpu.integerKernels=false` selects the float
kernels explicitly, for comparison. LoRA training's frozen forward always uses the float kernels,
because its backward pass differentiates that exact product.

Weights in the other quantized formats (Q2_K, Q3_K, Q4_0 to Q5_1 and the IQ formats) always run the
float-activation kernels: each row is decoded to floats, then multiplied with the activation.

The startup log names the kernels in use (`CPU quantized matmul: ...`).

## Lane width

The integer kernels run on 128-bit lanes by default, on every CPU. 256-bit kernels exist for CPUs
with 256-bit integer instructions (AVX2 or wider) and are selected with
`-Djuno.cpu.integerWidth=256`; they become the default once their throughput has been measured on
such CPUs. `auto` (the default) selects 128 and `128` forces it; any other value stops startup
with an error naming the property. The startup line reports the width chosen and the CPU's
preferred width, for example `CPU integer kernels: 128-bit lanes (host preferred 256-bit)`.
Forcing 256 on a CPU without 256-bit integer instructions gives the same results much more slowly.

If you have such a CPU, the hardware validation kit's `quick` suite compares both widths on your
machine ([Chapter 8.3](#ch-8-3)).

## Text encoders

Embedding models and rerankers keep float weights and run their matmuls, attention and activations at
the CPU's preferred float width, with one fused multiply-add per lane where the CPU has the instruction.
On a CPU without it (Intel before Haswell, AMD before Piledriver) they multiply, then add, at the same
vector width: the results differ from an FMA CPU's in the last bits only. The JVM's `UseFMA` flag
decides, once per process; with `--verbose` the log says when the CPU has no fused multiply-add.

## Threads (`--threads`)

Every CPU matmul (decode, prompt processing, the vision encoder, LoRA training) runs on one
persistent pool of exactly `--threads N` threads per JVM, the calling thread included. The
default is every available processor; in `cluster` mode each forked node takes an even share of
the cores unless `--threads` is given, and then the value applies to each node. Results are bit
for bit the same at any thread count.

Embedding applications set it with `JunoPlayer.Builder.threads(N)`, `CpuThreads.setThreads(N)`,
`-Djuno.threads=N` or `JUNO_THREADS`. A value that is not a positive integer is refused at
startup. The former `-Djuno.simd.pool.size` is no longer read and is refused with an error naming
`--threads`.

Leave cores free for other work by lowering `--threads`; when comparing runs, keep it the same on
both sides.

## Allocation

Steady-state CPU decode allocates little per token, so a long generation is not interrupted by
collection pauses. `jdk.ThreadAllocationStatistics.bytes_in_recording` in the metrics report shows
the figure for your run ([Chapter 7.1](#ch-7-1)).

## See also

- [Chapter 2.5 -- Key Design Decisions](#ch-2-5)
- [Chapter 13.1 -- Schedules and Batching](#ch-13-1)
- [Chapter 3.2 -- Flags](#ch-3-2)

---

[<- 13.6 GPU Tuning](#ch-13-6) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.8 Speculative Decoding ->](#ch-13-8)
