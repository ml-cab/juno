(ch-3-1)=
# 3.1. Commands

Unified stand-alone launchers sit at the project root: `./juno` on Linux/macOS,
`juno.bat` on Windows (delegates to `scripts\run.bat`). Requires JDK 25+ and pre-built jars
(`mvn clean package -DskipTests`).

> All examples in this reference use `./juno`. Replace with `juno.bat` on Windows and use
> backslashes for paths (for example `--model-path models\model.gguf`). All flags, environment
> variables, and subcommands are identical across platforms; on Windows inference runs on the CPU
> (see [Windows notes](#ch-6-3)).

| Command | Description |
|---------|-------------|
| `cluster` | 3-node cluster (default command): forked JVMs, real gRPC. Default `--pType pipeline`; `--pType tensor` runs the whole model on every node and sums their logits (no weight slicing, no speedup; see [Chapter 2.2](#ch-2-2)) |
| `local` | In-process REPL: all transformer shards in one JVM, no forking, no gRPC. On an embedding model (`bert`, `nomic-bert`): the embed console, which prints each typed line's token count, dimensions and first values ([Chapter 5.5](#ch-5-5)) |
| `lora` | LoRA fine-tuning REPL: single in-process JVM, adapter persisted to a `.lora` file |
| `merge` | Bake a trained `.lora` adapter into a new standalone GGUF; no sidecar needed at inference time |
| `lora-import` | Convert a GGUF LoRA adapter into a Juno `.lora` v2 checkpoint usable with `--lora-play`; see [Chapter 3.5](#ch-3-5) |
| `gguf-info` | Print a GGUF's metadata and tensor layout (name, shape, quantization type) as plain text; see [Chapter 3.9](#ch-3-9) |
| `health` | Standalone health-monitor HTTP server (no model); see [Chapter 3.10](#ch-3-10) |
| `test` | 12 automated real-model checks (6 on an embedding model); exits 0 if all pass, 1 if any fail; see [Chapter 3.7](#ch-3-7) |

## Juno modes topology

The four modes differ in how many OS processes and threads they use and in what each
one is for. The diagrams below use `--nodes 3` as the example, matching the table above.

### local

Single JVM parallelism for the distributed nature of Juno. `juno local --nodes 3` starts
4 threads inside one JVM: 1 coordinator thread and 3 node threads.

```mermaid
flowchart TB
    subgraph JVM["single JVM: juno local --nodes 3"]
        C[coordinator thread]
        N1[node thread 1]
        N2[node thread 2]
        N3[node thread 3]
        C --- N1
        C --- N2
        C --- N3
    end
```

### cluster

`cluster` is the default command. Separate JVMs run alongside one another on the same
machine, so `juno --nodes 3` (or `juno cluster --nodes 3`) starts 4 JVMs on localhost: 1
coordinator JVM and 3 node JVMs, talking over real gRPC. This is the most memory
consuming and slowest way to run Juno. For local inference, use `local` mode instead.

```mermaid
flowchart TB
    subgraph Host["localhost"]
        subgraph JC["JVM: coordinator"]
            C[coordinator]
        end
        subgraph J1["JVM: node 1"]
            N1[node]
        end
        subgraph J2["JVM: node 2"]
            N2[node]
        end
        subgraph J3["JVM: node 3"]
            N3[node]
        end
    end
    C -- gRPC --> N1
    C -- gRPC --> N2
    C -- gRPC --> N3
```

### lora

A separate, stand-alone mode for fine-tuning models, with its own set of options. It
runs as a single in-process JVM and persists the result to a `.lora` adapter file. The
adapter can then be applied to any Juno mode with `--lora-play`.

```mermaid
flowchart LR
    Base[base model .gguf] --> JVM
    Data[training data] --> JVM
    subgraph JVM["single JVM: lora REPL"]
        T[fine-tuning loop]
    end
    JVM --> Adapter[adapter .lora file]
    Adapter -. "--lora-play" .-> Local[local mode]
    Adapter -. "--lora-play" .-> Cluster[cluster mode]
```

### merge

Bakes an adapter file back into the model: `model.gguf` plus `adapter.lora` produces
`merged.gguf`. No sidecar `.lora` file or `--lora-play` flag is needed at inference
time afterward.

```mermaid
flowchart LR
    Model[base model .gguf] --> Merge[merge process]
    Adapter[adapter .lora] --> Merge
    Merge --> Output[merged.gguf]
```

## See also

- [Chapter 3.2 -- Flags](#ch-3-2)
- [Chapter 3.3 -- Local Mode](#ch-3-3)
- [Chapter 3.4 -- Cluster Mode](#ch-3-4)
- [Chapter 3.5 -- LoRA Mode](#ch-3-5)
- [Chapter 3.6 -- Merge Mode](#ch-3-6)
- [Chapter 3.7 -- Test Mode](#ch-3-7)
- [Chapter 3.9 -- Models: Hugging Face, Chat Templates, Inspection](#ch-3-9)
- [Chapter 3.10 -- Health Monitor](#ch-3-10)

---

[<- 2.6 Module Map](#ch-2-6) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.2 Flags ->](#ch-3-2)