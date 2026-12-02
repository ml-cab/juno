(ch-2-2)=
# 2.2. Distributed Inference

Juno splits transformer inference across JVM processes connected by gRPC. Two distribution
strategies are available, selected with `--pType` at startup. This page is the authoritative
description; the feature overview and README link back here instead of repeating it.

### Pipeline parallel (`--pType pipeline`, default)

Transformer layers are split into contiguous blocks and assigned to nodes. The activation
tensor flows serially: `node-1 -> node-2 -> node-3`. Each node holds a contiguous depth
slice. Adding nodes increases total VRAM, enabling larger models. Cost: N-1 sequential gRPC
hops per decode step.

```{mermaid}
flowchart TD
    subgraph Coordinator
        REST["REST / gRPC streaming"]
        Tok["Tokenizer, ChatTemplateFormatter, RequestScheduler"]
        Samp["Sampler (temperature / top-k / top-p)"]
        KV["KVCacheManager (GPU + CPU levels + PrefixCache trie)"]
        GL["GenerationLoop (prefill + decode + session KV reuse)"]
        REST --> Tok
        Tok --> GL
        GL --> KV
        GL --> Samp
    end

    subgraph "Node 1 (layers 0–7)"
        H1["LlamaTransformerHandler + NodeKVCacheAdapter + embed layer + optional LoraAdapterSet"]
    end
    subgraph "Node 2 (layers 8–14)"
        H2["LlamaTransformerHandler + NodeKVCacheAdapter + optional LoraAdapterSet"]
    end
    subgraph "Node 3 (layers 15–21)"
        H3["LlamaTransformerHandler + NodeKVCacheAdapter + output projection + optional LoraAdapterSet"]
    end

    GL -->|"gRPC activations (FLOAT16 / INT8 / FLOAT32)"| H1
    H1 -->|"gRPC activations (serial)"| H2
    H2 -->|"gRPC activations (serial)"| H3
    H3 -->|"logits"| GL
```

Every node also wires a `NodeKVCacheAdapter` into its handler, and, if a LoRA adapter is
attached, a read-only `LoraAdapterSet`.

Each node's transformer handler keeps the request's keys and values for its own layers (the
dense or paged KV of [Chapter 13.2](#ch-13-2)); the coordinator never holds model state. Nodes
listen on the loopback address when the launcher forks them; see [Cluster mode](#ch-3-4) for
what a cluster supports and what it refuses.

### Tensor parallel (`--pType tensor`)

**Current state: no weight slicing, no speedup.** The transport and the reduction are built,
but the per-layer weight slicing is not. Each node receives a rank, and no node uses it: every
node loads the whole model, runs all layers on all attention heads, and returns a complete logit
vector. The coordinator broadcasts the same tokens to every node, then adds the N returned
vectors element by element (star AllReduce). The cost is therefore N times the memory and the
compute of one node, for the same output speed or less. Use pipeline parallelism to split a
model across nodes.

```mermaid
flowchart TB
    Coord["Coordinator GenerationLoop"] -->|"broadcast same tokens (parallel)"| N1
    Coord -->|broadcast| N2
    Coord -->|broadcast| N3

    subgraph N1["Node 1 (rank 0)"]
        A1["Full model: all layers, all heads"]
    end
    subgraph N2["Node 2 (rank 1)"]
        A2["Full model: all layers, all heads"]
    end
    subgraph N3["Node 3 (rank 2)"]
        A3["Full model: all layers, all heads"]
    end

    N1 -->|complete logits| Reduce["Element-wise sum"]
    N2 -->|complete logits| Reduce
    N3 -->|complete logits| Reduce
    Reduce --> Sampler["Sampler"]
```

Because each node returns complete logits, the sum is N times one node's logits. The greedy
(argmax) token is the same as a single node's; at a temperature above zero the distribution is
sharper than a single node's, as if the temperature were divided by N. The shard planner
requires an even number of attention heads in this mode.

Slicing attention heads and FFN width per rank, with a reduction after each layer, is future
work. Until then, `--pType tensor` exists to exercise the cluster transport, not to scale a
model.

## See also

- [Chapter 2.3 -- Handler Routing](#ch-2-3)
- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 3.2 -- Flags](#ch-3-2)

---

[<- 2.1 Overview](#ch-2-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [2.3 Handler Routing ->](#ch-2-3)
