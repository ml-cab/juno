(ch-2-3)=
# 2.3. Handler Routing

Before a model loads, `ModelFileGate` reads its metadata and applies two checks: the
`general.architecture` value must have a verified handler, and a byte-level BPE vocabulary must
declare a pre-tokenizer split Juno implements. Then `ForwardPassHandlerLoader` dispatches on the
architecture:

```mermaid
flowchart LR
    GGUF["GGUF file"] --> Gate{"ModelFileGate: verified architecture and pre-tokenizer?"}
    Gate -->|"no"| Refuse["ERROR line, exit status 1"]
    Gate -->|"yes"| Loader["ForwardPassHandlerLoader"]
    Loader -->|"phi3"| Phi3["Phi3TransformerHandler, fused QKV + gate/up, LongRoPE"]
    Loader -->|"qwen3"| Q3["Qwen3TransformerHandler, per-head Q/K RMS norm"]
    Loader -->|"qwen3moe"| Q3M["Qwen3MoeTransformerHandler, routed experts, CPU"]
    Loader -->|"phi2"| Phi2["Phi2TransformerHandler, CPU"]
    Loader -->|"llama, mistral, tinyllama, qwen2, qwen2.5"| Llama["LlamaTransformerHandler"]
```

The architecture is checked first. A file whose architecture has no verified handler is refused
for that reason even when it also declares an unimplemented pre-tokenizer.

If a `.lora` adapter is attached, `load()` wraps the selected handler in the LoRA handler for its
family. Adapters are applied read-only during inference; the base GGUF on disk is never modified.

Each handler delegates its matrix multiplication to an injected `MatVec` implementation, chosen
independently of architecture routing:

```mermaid
flowchart LR
    Handler["Transformer handler (any architecture)"] --> MV{"MatVec implementation"}
    MV -->|CPU| Cpu["CpuMatVec: 8-bit activation integer kernels on the --threads pool"]
    MV -->|"NVIDIA GPU"| Cuda["CudaMatVec: packed K-quant kernels, cuBLAS FP16/FP32"]
    MV -->|"AMD GPU"| Rocm["RocmMatVec: rocBLAS FP16/FP32"]
    Cuda --> Bindings["GpuBindings (vendor-neutral, Panama FFI)"]
    Rocm --> Bindings
```

`CudaMatVec` and `RocmMatVec` both implement the sealed `GpuMatVec` interface, so a handler never
needs to know which GPU vendor it runs against. Weights upload once at load time;
`releaseGpuResources()` frees device memory on unload. See [GPU acceleration](#ch-2-4).

After `loadShard()`, every node also wires its handler into the KV cache manager, which keeps a
copy of each request's KV blocks in a GPU byte-budget level and a CPU (Caffeine W-TinyLFU) level:

```mermaid
flowchart LR
    Handler["Transformer handler (dense or paged KV)"] --> Adapter["NodeKVCacheAdapter"]
    Adapter -->|"serialise K/V rows into KVBlock"| Manager["KVCacheManager"]
    Manager --> GpuLevel["GPU level"]
    Manager --> CpuLevel["CPU level (Caffeine W-TinyLFU)"]
    Manager -.->|"restore on local cache miss"| Adapter
    Adapter -.->|"evict(requestId)"| Manager
```

Backend selection is automatic via `selectBindings()` in `GpuContext`: CUDA first, then ROCm,
then CPU. Override with `-Djuno.gpu.backend=cuda|rocm|auto`. `selectBackend()` in
`ForwardPassHandlerLoader` reads `JUNO_USE_GPU` and `-Djuno.cuda.device` (defaults to `0`).

## Verified architectures

| `general.architecture` | Handler | GPU-resident paths (CUDA) |
|---|---|---|
| `llama`, `mistral`, `tinyllama` | `LlamaTransformerHandler` | All |
| `qwen2`, `qwen2.5` | `LlamaTransformerHandler` (Q/K/V biases, split-half RoPE) | All |
| `phi3` | `Phi3TransformerHandler` | All |
| `qwen3` | `Qwen3TransformerHandler` | All; YaRN-scaled RoPE rotates on the host |
| `qwen3moe` | `Qwen3MoeTransformerHandler` | None (CPU on any backend) |
| `phi2` | `Phi2TransformerHandler` | None (CPU on any backend) |
| `bert` | `BertEncoderHandler` (text encoder, not a `ForwardPassHandler`) | None (CPU on any backend) |
| `nomic-bert` | `NomicBertEncoderHandler` (text encoder) | None (CPU on any backend) |
| anything else (`gemma`, `qwen35`, `jina-bert-v2`, ...) | none | Refused at load |

An embedding model passes the model-file check, then takes its own path: `TextEncoders.load` reads the
encoder's config from the file (refusing causal attention, an unknown pooling type, a missing tensor or a
shape that does not match), and the handler reads the whole input at once. The text-generation loader
refuses it, so cluster, LoRA and merge fail closed at startup.

The refusal message lists the supported values. See [Supported models](#ch-1-4) for the
user-facing summary and [Architecture support](#ch-4-2) for LoRA.

## See also

- [Chapter 2.2 -- Distributed Inference](#ch-2-2)
- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 1.4 -- Supported Models](#ch-1-4)

---

[<- 2.2 Distributed Inference](#ch-2-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [2.4 GPU Acceleration ->](#ch-2-4)
