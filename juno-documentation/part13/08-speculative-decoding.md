(ch-13-8)=
# 13.8. Speculative Decoding

Speculative decoding guesses several tokens ahead cheaply, then checks the whole guess against the
model in one batched pass, keeping the guessed tokens up to the first one the model disagrees with
and the model's own token at that point. Juno's output is **byte for byte identical** to plain
decoding (`--spec-type none`) whatever the guesses were: sampling runs exactly once per position,
in order, and always emits its own result. A bad guess costs time, never correctness.

| `--spec-type` | Where the guesses come from |
|---|---|
| `none` (default) | No speculation |
| `ngram-simple` | An ngram cache of the request's own prompt and generated tokens: when the last `--spec-ngram-n` tokens (default 3) occurred before, the tokens that followed them are proposed, up to `--spec-ngram-m` (default 4) |
| `draft-simple` | A second, smaller model given by `--model-draft PATH`, which must share the target's vocabulary (startup fails otherwise); it proposes up to `--spec-ngram-m` tokens per round |

```bash
./juno local --model-path model.gguf --api-port 8080 --spec-type ngram-simple
./juno local --model-path model.gguf --spec-type draft-simple --model-draft small-model.gguf
```

## When it helps

- **`ngram-simple`** proposes well when the output repeats what is already in the context:
  templated JSON, code edits that echo the input, extraction that quotes the prompt. On free-form
  new text it rarely finds a match and mostly falls back to plain decoding.
- **`draft-simple`** currently measures **slower** than plain decoding on the models tested, even
  though its output is identical. Use it only to experiment.

The batched verify pass exists on the LLaMA-family handler (Llama, Mistral, TinyLlama, Qwen2).
Phi-3, Qwen3, Phi-2 and Qwen3-MoE verify one position at a time: output is still identical, with no
speed benefit.

## Where it runs

- Single-request decoding only: REPL turns, and API requests that are not sharing a `--parallel`
  batch with another request. A request that lands in a batch decodes without speculation; startup
  warns when both are configured.
- `draft-simple` is local mode only. LoRA training, `--lora-play`, and cluster and tensor-parallel
  launches refuse `--model-draft` with an error. With `ngram-simple`, cluster pipelines take the
  serial verify path (identical output, no speed benefit).
- Context shifting works with `ngram-simple` and is refused with `draft-simple` ([Chapter 13.3](#ch-13-3)).
- Each round records a `juno.Speculation` JFR event with the tokens proposed and accepted, which
  is the figure to read when judging whether speculation pays on your workload.

## See also

- [Chapter 13.1 -- Schedules and Batching](#ch-13-1)
- [Chapter 3.2 -- Flags](#ch-3-2)
- [Chapter 7.1 -- JFR and Metrics](#ch-7-1)

---

[<- 13.7 CPU Tuning](#ch-13-7) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.9 Known Limitations ->](#ch-13-9)
