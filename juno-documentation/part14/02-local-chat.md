(ch-14-2)=
# 14.2. Local Chat

Module `local-chat` of the cookbook ([Chapter 14.1](#ch-14-1)). Class `cab.ml.juno.cookbook.LocalChat`
runs a GGUF model inside the application's JVM: no server, no forked processes. It builds the same
in-process pipeline as `./juno local` ([Chapter 3.3](#ch-3-3)) from Juno's public classes
(`ForwardPassHandlerLoader`, `LocalInferencePipeline`, `GenerationLoop`, `KVCacheManager`) and keeps
one chat session whose KV cache is reused from turn to turn.

`LocalChat` shows the wiring step by step. For the same result in fewer lines, the `JunoPlayer`
facade in `juno-player` does the wiring for you ([Chapter 1.3](#ch-1-3)).

## Single turn

```java
try (LocalChat chat = LocalChat.builder(Path.of("/path/to/model.gguf")).build()) {
    String reply = chat.chat("What is 2 + 2?");
}
```

| Builder method | Default | Description |
|---|---|---|
| `nodeCount(int)` | `3` | In-process pipeline shards; values below 1 become 1. `1` has the smallest memory footprint. |
| `useGpu(boolean)` | `true` | Use CUDA device `juno.cuda.device` (default 0) when it is available; otherwise the CPU. |
| `samplingParams(SamplingParams)` | `SamplingParams.defaults()` | Temperature, top-k, top-p, max tokens. `null` is rejected. |
| `systemPrompt(String)` | a context-retention prompt | Sent first on every request, not stored in the history. `null` or blank sends none. |
| `loraPlay(Path)` | none | A `.lora` adapter applied at inference ([Chapter 4.4](#ch-4-4)). |

`build()` reads the model header and tokenizer, plans the shards, loads the handlers and throws
`IOException` when the model or adapter cannot be read.

## Multi-turn session

Every `chat` call sends the whole history under one session ID. The KV cache keeps the earlier
turns, so only the new turn is prefilled.

```java
try (LocalChat chat = LocalChat.builder(modelPath)
        .nodeCount(1)
        .useGpu(false)
        .samplingParams(SamplingParams.defaults().withMaxTokens(128).withTemperature(0.7f))
        .build()) {
    chat.chat("My name is Viktor. Remember that.");
    String reply = chat.chat("What is my name?");
}
```

| Method | Description |
|---|---|
| `chat(String)` | One user turn; returns the reply and adds both to the history. Blank or `null` input throws `IllegalArgumentException`. |
| `resetHistory()` | Evicts the session's KV cache and starts a new session; the model stays loaded. |
| `history()`, `sessionId()` | The user and assistant turns so far; the current session ID. |
| `runInteractive(in, out)` | A terminal loop over the two streams; `exit`, `quit` or end of input ends it. |
| `close()` | Evicts the session and releases GPU resources. |

With `SamplingParams.deterministic()`, the same prompt in a fresh session gives the same reply.

## Applying a LoRA adapter

```java
try (LocalChat chat = LocalChat.builder(modelPath)
        .loraPlay(Path.of("/path/to/model.lora"))
        .build()) {
    String reply = chat.chat("What is the name of the AI assistant?");
}
```

This is the programmatic form of `./juno local --lora-play`. The adapter is a checkpoint written by
`LoraTrainer.save()`, by `LoRATuner` ([Chapter 14.3](#ch-14-3)) or by `/save` in `./juno lora`
([Chapter 3.5](#ch-3-5)).

## Tests

```bash
mvn test -pl local-chat -am        # builder checks and the model-backed chat tests
```

`LocalChatBuilderTest` checks the builder guards without a model. `LocalChatTest` loads the default
model ([Chapter 14.5](#ch-14-5)) once and checks a single-turn reply, recall of a fact across turns,
that a reset forgets it, deterministic repeatability, history bookkeeping, `runInteractive` and
blank-input rejection. The conversation tests decode greedily (`SamplingParams.deterministic()`), so
with the pinned model each reply is the same on every run; the recall prompts are chosen for that
model, and another model may answer them differently.
