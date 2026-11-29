(ch-13-3)=
# 13.3. Context Length

## Maximum sequence length

A request's prompt plus generated tokens can reach 32,768 positions, the KV cache's capacity. One
family is limited further: a Phi-3 file that carries both `rope_factors_short` and
`rope_factors_long` (Phi-3.5-mini, the Phi-3 128k variants) rotates with the short factors and is
limited to its original training context, `rope.scaling.original_context_length` (4,096 tokens on
Phi-3.5-mini). The long factors are meant for sequences configured past that length; rotating a
short sequence with them damages it. A sequence reaching the limit fails with an error naming it
rather than continuing on factors it did not start with. This applies on every path: CPU and GPU,
local and cluster, inference and LoRA training.

## Context shifting

By default a request that reaches its limit fails with an error. With context shifting on, it
continues instead: before the position that would cross the limit, Juno drops the oldest half of
the tokens after the system prompt from the request's KV and moves the rest down.

Turn it on for every request with `--context-shift on` (`JUNO_CONTEXT_SHIFT`), or per request with
`x_juno_context_shift: true` on chat completions, `contextShift: true` on `/v1/inference`,
`JunoPlayer.Builder.contextShift(true)` or `JunoHttpClient.withContextShift(true)`. A request's own
`false` keeps the failing behaviour even when the server default is on.

- **Limit.** The lowest limit of the handlers serving the request: 32,768 positions, or 4,096 on
  Phi-3.5-mini, which therefore shifts at 4,096 and never reaches its long-context factors.
- **What is kept.** The system prompt: the tokens the conversation shares with its leading system
  messages (which also covers templates that fold the system text into the first user turn, as
  Mistral's and Phi-3's do), or only the BOS token when there is none. A system prompt filling half
  the context or more is refused with HTTP 400, since a shift would have no room to work.
- **Kept keys are rotated, not recomputed.** Each kept key is turned to its new position, which is
  exact for rotary position embeddings and far cheaper than re-running the kept tokens. The kept
  tokens keep the values they were computed with, including what they took from the tokens since
  dropped; that is what a shift is, and why the result differs from a fresh request given only the
  kept tokens. With `q8_0` or `q4_0` keys each shift re-encodes the moved keys once.
- **Prompts longer than the context** are cut before the first forward pass to the system prompt
  plus the latest tokens, filling half the context after the system prompt, so generation has room.
- **GPU.** The host KV is shifted, and the device copy that attention reads is shifted in place on
  the GPU (rotated there, nothing re-uploaded); a quantized device copy is rewritten from the
  shifted host rows. GPU attention and the decode region keep running after a shift.
- **Cost.** The step that shifts is a few times slower than an ordinary decode step at the same
  depth; the step after it attends over half the context, which pays for most of that.
- **Sessions.** A turn that shifted, or whose prompt was cut, no longer offers its KV to the next
  turn as a reusable prefix: the next turn prefills from the start (and is cut to fit in turn).
- **Surfaces.** Single requests, `--parallel` batches (only the member that reaches the limit
  shifts) and `--schedule continuous` all shift; so do `--lora-play` and every handler family.
- **Refused** (HTTP 400, or a startup error for the flag): cluster and tensor-parallel deployments,
  whose nodes have no call to shift a request's cache, and `--spec-type draft-simple`, whose draft
  model's cache would no longer line up (`ngram-simple` works).
- **Images.** A request carrying an image fails at the limit rather than drop or move its image
  tokens; text-only requests on a vision model shift normally.
- **Observability.** Each shift records a `juno.ContextShift` JFR event.

## Sliding-window attention

A model file can declare that some or all of its layers attend only to the most recent tokens.
Juno applies the window exactly where the file declares it, with no flag: a windowed layer's token
at context length `n` attends to the last `W` keys, a global layer to all of them. A file that
declares no window computes exactly what it did before.

- **Keys.** `<arch>.attention.sliding_window` is the width `W`; absent or 0 means no window.
  `<arch>.attention.sliding_window_pattern` says which layers: absent means every layer is
  windowed; a boolean array with one entry per layer (`true` = windowed) must have
  `<arch>.block_count` entries; an integer period `N` makes the last layer of each period global
  (`N = 1`: every layer global; `N = 0`: every layer windowed).
- **Malformed keys are refused at load**, naming the key. Juno does not guess which layers a file
  meant to window.
- **A window wider than any reachable context changes nothing** (Phi-3.5-mini declares a 262,144
  token window against its 4,096 token limit).
- **Phi-3-mini-4k** was trained with a 2,047-token window on every layer. A conversion that declares
  `phi3.attention.sliding_window = 2047` gets it applied; some conversions omit the key, and Juno
  then applies no window, so output degrades past 2,047 tokens. `./juno gguf-info` shows whether a
  file declares it, and a `phi3` file with a 4,096-token context and no window key is named in a
  warning at load. Juno does not infer a window the file does not declare.
- **Every path.** CPU and CUDA attention (prefill, decode, batched decode, the device regions),
  dense and paged KV, every handler family, `--lora-play`, and LoRA training (keys outside a
  windowed layer's window get no gradient). Pipeline and tensor-parallel nodes read the pattern at
  the model's own layer numbers.
- **Memory.** The KV cache still stores every position; the window narrows what attention reads,
  not what is kept. Context shifting applies to windowed models as to any other.

## See also

- [Chapter 13.2 -- KV Cache](#ch-13-2)
- [Chapter 1.4 -- Supported Models](#ch-1-4)
- [Chapter 3.9 -- Models: Hugging Face, Chat Templates, Inspection](#ch-3-9)

---

[<- 13.2 KV Cache](#ch-13-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.4 Sessions ->](#ch-13-4)
