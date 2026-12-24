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
| `quantize` | Write a quantized copy of an F32, F16 or BF16 GGUF in one of the formats Juno reads back (Q8_0, Q6_K, Q5_1, Q5_K, Q5_0, Q4_1, Q4_K, Q4_0, Q3_K, Q2_K); see [quantize](#quantize-command) below |
| `lora-import` | Convert a GGUF LoRA adapter into a Juno `.lora` v2 checkpoint usable with `--lora-play`; see [Chapter 3.5](#ch-3-5) |
| `gguf-info` | Print a GGUF's metadata, how its vocabulary is cut and merged, and its tensor layout (name, shape, quantization type) as plain text; see [Chapter 3.9](#ch-3-9) |
| `ret-eval` | Score retrieval modes (vector, keyword, hybrid, automatic, optionally with a reranker) on a folder of documents and question sets of known answer; writes `report.html`, `report.txt`, `report.tsv`; see [Chapter 5.7](#ch-5-7) |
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

(quantize-command)=
## quantize

Writes a quantized copy of a GGUF (or llamafile) whose weights are F32, F16 or BF16. Every
target format is one Juno also reads, so the output loads in `local`, `cluster`, `lora`, `test`
and the REST server like any downloaded file of that type.

```bash
./juno quantize --model-path models/tinyllama-f16.gguf --type Q4_K
./juno local --model-path models/tinyllama-f16-Q4_K.gguf
```

Target formats (`--type`, case ignored), most precise first:

| `--type` | Block | Bits per weight | Encoding |
|----------|-------|-----------------|----------|
| `Q8_0` | 32 | 8.5 | one scale per block, rounded to nearest |
| `Q6_K` | 256 | 6.56 | 16 scales per block, searched for the least error |
| `Q5_1` | 32 | 6.0 | scale and minimum per block, rounded to nearest |
| `Q5_K` | 256 | 5.5 | 8 scales and minimums per block, searched |
| `Q5_0` | 32 | 5.5 | one scale per block, rounded to nearest |
| `Q4_1` | 32 | 5.0 | scale and minimum per block, rounded to nearest |
| `Q4_K` | 256 | 4.5 | 8 scales and minimums per block, searched |
| `Q4_0` | 32 | 4.5 | one scale per block, rounded to nearest |
| `Q3_K` | 256 | 3.44 | 16 scales per block, searched |
| `Q2_K` | 256 | 2.63 (2.84 with the Q3_K matrices) | 16 scales and minimums per block, searched |

What happens to each tensor:

- Every tensor of two or more dimensions is encoded to `--type`.
- The output projection (`output.weight`, or `token_embd.weight` on a model that ties the two)
  gets Q6_K when `--type` has fewer bits per weight: it is the matrix most sensitive to
  quantization error.
- `Q2_K` writes only the token embedding and the attention query and key matrices in Q2_K; the
  attention value and output and the feed-forward matrices are Q3_K, as in published Q2_K files.
  With every matrix in Q2_K a 1.1B model no longer answers coherently.
- A row whose length is not a multiple of 256 takes a 32-weight format of the next precision up
  (Q2_K and Q3_K to Q4_0, Q4_K to Q5_0, Q5_K to Q5_1, Q6_K to Q8_0); a row that is not a
  multiple of 32 keeps its type.
- One-dimensional tensors (norms, biases) and expert routers (`ffn_gate_inp`) keep their type.

The command prints each tensor that takes the output projection's type, a fallback or its own type,
and why, then a summary with the tensor count per type and both file sizes. Metadata is copied unchanged except
`general.file_type` (set to the target's) and `general.quantization_version` (set to 2).

Refused, each with one `ERROR:` line and exit status 1, before anything is written:

- an IQ type (`IQ1_S` to `IQ4_XS`): Juno reads them, but encoding them needs importance data;
- F32, F16 or BF16 as `--type`, and any name not in the table;
- a source whose weight tensors are already quantized (requantizing compounds the error: start
  from the unquantized file);
- an architecture Juno has no handler for, as at every other entry point (a vision projector
  file, architecture `clip`, included);
- an `--output` that is the model file, however it is spelled.

The output is written as `<output>.part` and renamed when complete, so a failed or interrupted
run never leaves a truncated file under the output name. The source is read through a read-only
mapping one chunk of rows at a time, so the default 4 GB heap serves any model size; rows are
encoded in parallel on as many CPU threads as `JUNO_THREADS` sets (default: every core). Flags:
[Chapter 3.2](#ch-3-2).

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
