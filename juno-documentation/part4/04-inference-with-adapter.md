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
its own factor (a bare path is scale `1.0`). At load the adapters are joined into one adapter of
their summed rank, each one's scale folded into its columns, so the result equals running each
adapter and adding the results. The base model's weights are never changed: at every token each
adapted projection adds the adapter's low-rank term to the base output, a cost that grows with the
summed rank, not with the number of files. QA-LoRA and DoRA checkpoints are accepted only alone at
scale `1.0`.
See [Chapter 3.5](#ch-3-5).

**What changes under an adapter.**

- The frozen weights are held on the GPU as they are without an adapter: packed where a kernel
  multiplies the format (`--mmq auto`, the default on CUDA; the local REPL prints a confirmation
  line), FP16, 2 bytes per weight, for every other format and with `--mmq off`; the REPL says which
  formats are expanded and why. When they do not fit, all of them are multiplied on the CPU. The
  output projection of Phi-3 and Qwen3 models runs on the CPU under an adapter.
- The adapter is applied on the host, so attention runs on the CPU (`--gpu-attention` is ignored)
  and the device-resident decode region does not run.
- A decode batch (`--parallel` above 1, the continuous schedule) runs one request at a time;
  replies do not change, batching adds no throughput, and startup says so.
- Prompts are not shared across requests (`--prefix-cache-tokens`).
- `--lora-play` adapters apply to every request. To pick adapters per request, use
  `--lora-serve` (below).

**Adapters per request (`--lora-serve`).** One server loads several adapters and each request
picks its own:

```bash
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8080 \
  --lora-serve billing=adapters/billing.lora,tone=adapters/tone.lora:0.5
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "tinyllama",
  "messages": [{"role": "user", "content": "How do I update my card?"}],
  "x_juno_loras": [{"name": "billing"}, {"name": "tone", "scale": 0.5}]}'
```

- `x_juno_loras` (chat completions) and `loras` (native `/v1/inference`) list
  `{"name", "scale"}` objects; `scale` defaults to `1.0` and multiplies the scale the adapter is
  served at. Several adapters add up, as with several `--lora-play` files.
- A request without the field gets the base model, plus any `--lora-play` adapters, which still
  apply to every request.
- A request naming one adapter at scale `1.0` computes exactly what `--lora-play` with that file
  computes. Each distinct selection is combined once and kept.
- Requests without the field run on the same adapter-playing path as the others, so their
  replies can differ slightly from a server started without any adapter.
- A session that changes its adapters between turns starts from an empty KV cache: KV written
  under other adapters is not reused.
- Refused with HTTP 400 naming the field: another shape, an adapter the server does not serve, or
  any selection on a server started without `--lora-serve`. At startup: `--lora-serve` with
  `./juno lora` (training) and with `--session-dir` (a saved session's KV does not record its
  adapters). QA-LoRA and DoRA adapters play only through `--lora-play`.
- Cluster mode forwards the selection to every node with each forward pass; the facade offers
  `JunoPlayer.Builder.loraServe(...)` and `JunoHttpClient.withLoras(...)`
  ([Chapter 4.6](#ch-4-6)).

The other way to serve several adapters is one process per adapter, routing each request by
adapter profile: the cookbook's adapter router ([Chapter 14.5](#ch-14-5)).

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
