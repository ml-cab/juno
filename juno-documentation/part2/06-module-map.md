(ch-2-6)=
# 2.6. Module Map

## Modules (overview)

| Module | Role |
|---|---|
| `juno-bom` | Maven BOM, aligned versions for all `cab.ml` artifacts |
| `api` | OpenAPI spec, protobuf/gRPC contracts |
| `registry` | Shard planning, model registry, `ModelIdResolver` (model-id resolution shared by the REST handlers) |
| `coordinator` | `RequestScheduler`, `GenerationLoop`, REST (`InferenceApiServer`, OpenAI and embeddings handlers, session endpoints); `ContinuousBatchEngine` for the `continuous` schedule; `ServeSchedulePolicy` (cluster launches fall back to `static`); constrained decoding (`GrammarSession`, `JsonSchemaToGbnf`, tool-call grammars); speculative decoding |
| `node` | `GgufReader`, `ModelFileGate`, transformer handlers, `MatVec` backends (`CpuMatVec`, `CudaMatVec`, `RocmMatVec`), CPU integer kernels and the `--threads` worker pool, GPU FFI (`GpuBindings`), CUDA kernels and device-resident regions, LoRA training handlers |
| `kvcache` | Dense KV (`static` schedule), paged KV with shared pages and idle-page reclaim (`continuous`), row codecs (`f16`, `f32`, `q8_0`, `q4_0`), `KVCacheManager` |
| `lora` | Adapter tensors, `.lora` checkpoint format, AdamW with LoRA+ groups, multi-adapter playback merge (no GGUF, no CUDA) |
| `vision` | CLIP/SigLIP encoder, image patch embedding, vision-aware forward pass decorator; see [Part 12](#ch-12-1) |
| `tokenizer` | GGUF tokenizers (SentencePiece, byte-level BPE with pre-tokenizer splits), chat templates including the GGUF-embedded template engine |
| `sampler` | Sampling parameters and samplers: temperature, top-k, top-p, penalties, seed, grammar masks |
| `health`, `metrics` | Health monitor; JFR events and the metrics extractor |
| `juno-player` | CLI (`ConsoleMain`), cluster harness, `lora-import`, `gguf-info`, merge, the `JunoPlayer` / `LoraTrainer` / `JunoHttpClient` facades, the model store (`cab.ml.juno.player.models`, [Chapter 3.11](#ch-3-11)) |
| `retrieval` | Keyword and vector search in one JVM: `Retriever`, `Bm25Index`, `ExactVectorIndex`, rank fusion, the `JunoPlayer` adapters `PlayerEmbedder` / `PlayerReranker`, `Chunker` ([Chapter 5.7](#ch-5-7)); depends on `juno-player` |
| `juno-master`, `juno-node` | Shaded deploy jars (standalone coordinator and node executables) |

The hardware validation kit is a separate repository, `juno-test-kit`; see
[Chapter 8.3](#ch-8-3). Nothing in this repository depends on it.

## Module dependencies

```
juno-master (fat jar)
    +-- juno-player
    |     +-- vision
    |     +-- coordinator
    |     +-- health, metrics
    +-- coordinator
    |     +-- node
    |     +-- kvcache, sampler, tokenizer, registry, api
    +-- node
          +-- lora
          +-- kvcache
          +-- registry, health, api

juno-node (fat jar)
    +-- coordinator
    +-- node
    +-- health

vision
    +-- node, registry, tokenizer
```

All modules share a common parent POM (`cab.ml:juno`) that manages dependency versions,
compiler settings, and plugin configuration.

## See also

- [Chapter 2.1 -- Overview](#ch-2-1)
- [Chapter 2.3 -- Handler Routing](#ch-2-3)

---

[<- 2.5 Key Design Decisions](#ch-2-5) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.1 Commands ->](#ch-3-1)
