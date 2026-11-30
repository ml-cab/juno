(ch-13-1)=
# 13.1. Schedules and Batching

Part 13 is about serving: how Juno handles concurrent requests, its KV cache, long contexts,
sessions, structured output, and how to tune the GPU and the CPU. Every setting here applies to
`./juno local` and its REST API; [Cluster mode](#ch-3-4) lists what a cluster does differently.

## Two serving schedules

| | `static` (default) | `continuous` |
|---|---|---|
| KV layout | Dense rows per request, grown to the request's prompt plus `max_tokens` | Pages of `--kv-page-size` tokens (default 16) from a shared pool |
| Batching | Requests arriving within `--batch-window-ms` of each other decode together, up to `--parallel` | A running set: requests join and leave at any engine step, up to `--parallel` (8 when `--parallel` is 1) |
| Long prompts | Prefilled before decoding starts, in `--prefill-batch` windows | Advanced in `--prefill-batch` chunks inside the same engine steps as other requests' decode |
| Streaming | Each SSE request decodes on its own | SSE and blocking requests share engine steps |
| Cluster | Supported | Falls back to `static` with a startup warning |

```bash
# A local API server batching up to 8 concurrent requests
./juno local --model-path model.gguf --api-port 8080 --parallel 8

# Continuous schedule
./juno local --model-path model.gguf --api-port 8080 --schedule continuous --parallel 8
```

**Which to use.** `static` with `--parallel 8` is the recommended setting for an API server with
concurrent clients. `continuous` exists for mixed traffic: when long prompts arrive while short
requests are decoding, its chunked prefill keeps the short requests' time to first token low,
because decode is preferred whenever the step's slot budget is full. It is not a throughput upgrade
over `static`: with requests that arrive together, `static` batches deliver more tokens per second.

## Static batching

`--parallel N` (default `1`, no batching) lets up to N requests decode together. A batch
dispatches `--batch-window-ms` (default `50`) after its first request, or as soon as N requests
have arrived, so a request with no company waits up to that long. Both the CPU and the GPU decode a
batch faster per token than the same requests one at a time, and at lower mean latency.

## Batching does not change answers

- **CPU.** With the default integer kernels, every request in a decode batch is computed with the
  arithmetic it gets alone, bit for bit, so a greedy reply does not depend on what else is being
  served. The continuous schedule's decode steps behave the same.
- **GPU.** A batch decodes in the device-resident decode region ([GPU tuning](#ch-13-6)), row for
  row as a single request would, bit for bit, on every layer the region runs whole. A handler
  without the region (Phi-2, Qwen3-MoE) uses a host-driven batch path that can differ from a
  single request in the last bits, and says so at startup.

## When batching is limited

- **Cluster.** A batch decodes one request at a time on each node, because batched device decode
  runs in local mode only; replies do not change, throughput does not rise. Keep `--parallel 1`.
- **`--lora-play`.** The adapter is applied on the host, outside batched decode, so a batch runs
  one request at a time; startup says so.
- **Speculative decoding** runs only for a request decoding alone; a request in a batch decodes
  without it ([Chapter 13.8](#ch-13-8)).
- **Embeddings** are never batched ([Chapter 5.5](#ch-5-5)).

## Prefill windows (`--prefill-batch`)

A prompt is processed in windows of up to `--prefill-batch` tokens.

- **Local mode and the `JunoPlayer` facade, `static`, GPU:** by default the window is the widest
  whose device footprint fits half of the free device memory after the weights are uploaded (less
  the room kept for one request's attention KV copy), which normally covers the whole prompt. It
  falls back to `32` when device memory is tight.
- **Everywhere else** the default is `32`: on the CPU a wider window does not change prefill time;
  under `continuous` the chunk is the unit decode steps interleave with, and a narrow one keeps
  other requests' time to first token low; on a cluster the nodes prefill one token per call.
- An explicit `N` overrides the default on any surface; `1` gives per-token windows.
  `--prefill single` replaces windowed prefill with the original per-token loop, for comparison.
- Under `continuous`, `-Djuno.continuous.mixedPrefill=false` (or `0`) prefills each prompt whole
  when it is admitted, instead of in chunks mixed with other requests' decode steps. It is kept for
  comparison; the startup log says when it is in effect.

## See also

- [Chapter 13.2 -- KV Cache](#ch-13-2)
- [Chapter 13.6 -- GPU Tuning](#ch-13-6)
- [Chapter 3.4 -- Cluster Mode](#ch-3-4)

---

[<- 12.7 Testing](#ch-12-7) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.2 KV Cache ->](#ch-13-2)
