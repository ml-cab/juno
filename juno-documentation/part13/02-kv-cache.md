(ch-13-2)=
# 13.2. KV Cache

Each request keeps the keys and values of every position it has processed. This chapter covers
how they are stored, how much memory they take, and how they are shared between requests.

## Element types (`--cache-type-k`, `--cache-type-v`)

| Type | Bytes per 32 values | Notes |
|---|---|---|
| `f16` (default) | 64 | IEEE half floats |
| `f32` | 128 | Float32 rows; on a GPU launch the device copy still holds FP16, and startup says so |
| `q8_0` | 34 | Blocks of 32 values with an FP16 scale and 8-bit steps |
| `q4_0` | 18 | Blocks of 32 values with an FP16 scale and 4-bit steps |

K and V are set separately. CPU attention reads the stored rows in place, decoding each head's
slice inside the attention loop, so no float copy of the cache is made.

**Quality.** `q8_0` for both K and V is practically indistinguishable from float rows. The keys
are the sensitive half: `q4_0` keys lose noticeable quality on some models (Qwen2.5 in
particular), while `q4_0` values do not. For a 4-bit cache use
`--cache-type-k q8_0 --cache-type-v q4_0`; `--cache-type-k q4_0` remains available and prints a
startup warning naming this alternative.

**On a GPU.** The device copy of each request's KV that GPU attention reads is stored as the same
blocks, so a quantized type lets proportionally more sessions fit beside the weights, and the
attention kernel dequantizes inside the kernel. A model whose head width is not a multiple of 32
keeps an FP16 device copy and says so at startup. LoRA training ignores these types.

## How much the host KV holds

Under `static`, a request's host KV grows toward the most positions the request can write, its
prompt plus `max_tokens` (doubling from 64 positions, never past that count; cluster nodes are
told too), so a request holds no more than it can use. The host KV of a finished request is kept
for the next one rather than allocated again, so an idle server holds one request's KV at the
capacity it reached; the peak does not grow.

## Paged KV (`--schedule continuous`)

Under `continuous`, KV is held in pages of `--kv-page-size` tokens (default `16`) from a shared
pool. CPU attention reads the pages in place and gives the same output bits as dense KV at every
page size. Pages are reference-counted: a page shared between requests is copied only when one of
them writes to it.

**Idle page reclaim.** A page every request has released stays in the pool and is reused first.
Pages left unused for a whole reclaim period give their memory back to the heap from a background
thread, so a burst of long requests does not keep its memory after the load drops. The period is
one minute (`-Djuno.kv.reclaimPeriodMs=MS`; `0` turns reclaim off). Pages in use, and pages held by
a session or a kept prompt, are never touched. `/v1/cluster/health` reports `kvPagesLive`,
`kvPagesIdle`, `kvPagesReclaimed` and `kvPageBytes`.

## Shared prompts (`--prefix-cache-tokens`)

Juno keeps the prompt KV of finished requests, so that a later request whose prompt starts the
same way (one system prompt across many clients, two users opening with the same message) starts
from that KV instead of computing it.

- **Budget.** `--prefix-cache-tokens N` prompt positions, by default as many as a quarter of the
  heap holds and at most one context; held prompts are released least recently used first; `0`
  turns sharing off. The startup line states the budget and its size in MiB, or why sharing is off.
- **Paged and dense.** Under `continuous` a request shares the kept pages, copy-on-write; under
  `static` the rows are copied. With GPU attention the shared rows are copied into the request's
  device KV too, so the device also skips the prefix.
- **Replies.** On the CPU a reply is unchanged by sharing. On a GPU it can differ: a prefill window
  of more than eight positions runs a different kernel from a narrower one, so a position's values
  depend on the window it was computed in, and starting from a kept prompt moves the windows. With
  `--prefill-batch 1` the reply is unchanged on a GPU too.
- **Never shared:** requests with an image, `--lora-play`, a cluster's remote nodes, and a `q8_0`
  or `q4_0` host KV beside a GPU attention copy that stays FP16; a value above 0 there fails at
  startup.
- `/v1/cluster/health` reports `sharedPrefixHits`, `sharedPrefixTokens`, `sharedPrefixHeldTokens`
  and `sharedPrefixBudget`.

A session (`x_juno_session_id`) resumes only from its own earlier turns' KV; its first turn may
start from a kept prompt, which is a copy no other request writes. See [Sessions](#ch-13-4).

## Failed requests

A request that fails, at any point, releases its KV on every stage, so a failed request cannot leak
memory or leave a stale prefix behind.

## See also

- [Chapter 13.1 -- Schedules and Batching](#ch-13-1)
- [Chapter 13.3 -- Context Length](#ch-13-3)
- [Chapter 13.4 -- Sessions](#ch-13-4)

---

[<- 13.1 Schedules and Batching](#ch-13-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.3 Context Length ->](#ch-13-3)
