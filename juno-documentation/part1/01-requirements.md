(ch-1-1)=
# 1.1. Requirements

- JDK 25+
- Maven 3.9+
- GPU nodes (optional): CUDA 12.x with an NVIDIA driver (Linux), or ROCm 6+ with an AMD driver
  (Linux). CPU-only inference requires neither.

**Windows:** `juno.bat` at the project root delegates to `scripts\run.bat`. Requires JDK 25+ on
`PATH` or `JAVA_HOME` set. On Windows Juno runs on the CPU: the CUDA backend loads the Linux
library names only, so GPU acceleration is not available on Windows yet, and ROCm is Linux-only.
All flags and environment overrides in the [CLI reference](#ch-3-2) apply equally on Windows. See
[Windows notes](#ch-6-3) for the full list of platform differences.

## Stack

Node coordination and inference RPCs use gRPC with protobuf contracts from the `api` module. GPU
work is backed by Panama FFI (`java.lang.foreign`) against two vendor libraries:

- **NVIDIA:** CUDA 12.x + cuBLAS. `CudaBindings` resolves `libcudart.so.12` and
  `libcublas.so.12`; Juno's own CUDA kernels (packed K-quant matmul, attention, the device-resident
  layer regions) ship as precompiled PTX alongside their `.cu` sources.
- **AMD:** ROCm 6+ + rocBLAS. `RocmBindings` resolves `libamdhip64.so` and `librocblas.so`;
  `RocmMatVec` mirrors the device-resident FP32/FP16 matmul paths. Juno's CUDA-only kernels have no
  ROCm counterpart yet; see [GPU acceleration](#ch-2-4).

Backend is auto-selected at startup: CUDA first, then ROCm, then CPU. Override with
`-Djuno.gpu.backend=cuda|rocm|auto`. The CPU path uses integer-dot kernels built on the JDK
Vector API, which needs `--add-modules jdk.incubator.vector` at run time; the launchers pass it,
and an embedding application should pass it too (without it, the slower float kernels run, with
the same results). The coordinator HTTP surface (REST and SSE) is implemented with Javalin.

## See also

- [Chapter 1.2 -- Quickstart: Local Player](#ch-1-2)
- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 1.4 -- Supported Models](#ch-1-4)

---

[Table of Contents](../index.md) &nbsp;|&nbsp; [1.2 Quickstart: Local Player ->](#ch-1-2)
