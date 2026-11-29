(ch-4-4)=
# 4.4. Inference with a Trained Adapter

**How `--lora-play` routes through the stack:**

```
ConsoleMain (--lora-play PATH)
    |
    +-- local mode: LoraAdapterSet.load(path)
    |                    +-- ForwardPassHandlerLoader.load(model, ctx, backend, adapters)
    |                              +-- LoraTrainableHandler (inference-only, no optimizer)
    |
    +-- cluster mode: ClusterHarness.withLoraPlay(path)
                           +-- launchNode(): -Djuno.lora.play.path=PATH injected per JVM
                                    +-- EmbeddedNodeServer.loadShard()
                                             +-- LoraAdapterSet.load(Path.of(property))
                                             +-- ForwardPassHandlerLoader.load(..., adapters)
```

Trained adapters are applied in any mode without entering the training REPL.

**`local` mode:**
```bash
./juno local --model-path /path/to/model.gguf --lora-play /path/to/model.lora
```

`--lora-play` samples with the usual default temperature (`0.7`). For deterministic recall of
trained facts pass `--temperature 0`, which selects greedy decoding; at higher temperatures a
nearby base-model continuation may be selected instead of the memorised answer.

**Several adapters at once.** `--lora-play a.lora:0.5,b.lora:1.0` applies each adapter scaled by
its own factor (a bare path is scale `1.0`); the scales are folded into one merged adapter at load,
so there is no per-token cost. QA-LoRA and DoRA checkpoints are accepted only alone at scale `1.0`.
See [Chapter 3.5](#ch-3-5).

**What changes under an adapter.**

- On CUDA with packed weights (`--mmq auto`, the default), the frozen weights stay packed under
  the adapter and the local REPL prints a confirmation line.
- The adapter is applied on the host, so attention runs on the CPU (`--gpu-attention` is ignored)
  and the device-resident decode region does not run.
- A decode batch (`--parallel` above 1, the continuous schedule) runs one request at a time;
  replies do not change, batching adds no throughput, and startup says so.
- Prompts are not shared across requests (`--prefix-cache-tokens`).
- Per-request adapter selection (`x_juno_loras`) is refused with HTTP 400; adapters are
  process-wide.

**`cluster` mode:**
```bash
./juno --model-path /path/to/model.gguf --lora-play /path/to/model.lora
```

In cluster mode, `ClusterHarness.withLoraPlay(path)` injects `-Djuno.lora.play.path=PATH`
into every forked node JVM. Each node loads the adapter before building its
`ForwardPassHandler`.

**AWS deployed cluster:**
```bash
./launcher.sh juno-deploy.sh setup \
  --lora-play /absolute/path/to/model.lora \
  --model-url https://...
```

See [AWS deployment](#ch-6-2) for the full deployment flow.

## See also

- [Chapter 4.5 -- Merging Adapters](#ch-4-5)
- [Chapter 3.3 -- Local Mode](#ch-3-3)
- [Chapter 6.2 -- AWS Deployment](#ch-6-2)

---

[<- 4.3 Training Guide](#ch-4-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [4.5 Merging Adapters ->](#ch-4-5)
