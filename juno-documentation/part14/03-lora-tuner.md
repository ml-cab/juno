(ch-14-3)=
# 14.3. LoRA Tuner

Module `lora-tuner` of the cookbook ([Chapter 14.1](#ch-14-1)). It fine-tunes a GGUF model with LoRA
inside the application's JVM and serves the result, in two ways:

- `cab.ml.juno.cookbook.LoRATuner`: one handle that trains and chats through the same handler, so
  each training call is visible to the next `chat` call at once.
- `LoraTrainer` (in `juno-player`) to train and save, then `LocalChat.loraPlay`
  ([Chapter 14.2](#ch-14-2)) to load the adapter in a fresh model: the shape of an application that
  trains once and serves later.

The base weights stay frozen; only the A/B adapter matrices of the attention `wq` and `wv`
projections are trained ([Chapter 4.1](#ch-4-1)). For rank 8 on TinyLlama 1.1B that is 720,896
trainable parameters, a 2.8 MB F32 adapter. Which architectures train: [Chapter 4.2](#ch-4-2).

## LoRATuner

```java
try (LoRATuner tuner = LoRATuner.builder(Path.of("/path/to/model.gguf")).build()) {
    tuner.trainQA("What is your name?", "Juno");
    tuner.save();
    String reply = tuner.chat("What is your name?");
}
```

| Builder method | Default | Description |
|---|---|---|
| `adapterPath(Path)` | `<model-stem>.lora` beside the model | Loaded when the file exists, otherwise new adapters are initialised (B = 0); `save()` writes here. |
| `rank(int)` | `8` | Low-rank dimension; below 1 is rejected. |
| `alpha(float)` | equal to `rank` | Scaling; the effective delta scale is `alpha / rank`. |
| `lr(double)` | `1e-4` | Adam learning rate; 0 or below is rejected. |
| `stepsQa(int)` | `10` | Passes per `trainQA` call, one gradient step per phrasing each; at least 1. |
| `stepsText(int)` | `50` | Passes per `trainText` / `trainFile` call, one gradient step per chunk each; at least 1. |
| `earlyStop(float)` | `0.25` | A training call stops after the first pass whose loss is below this; `0` runs every pass. |
| `chunkTokens(int)` | `32` | Tokens per training chunk; at least 2. Smaller is faster per step on a CPU. |
| `samplingParams(SamplingParams)` | `SamplingParams.defaults()` | Sampling for `chat`. |

| Method | Description |
|---|---|
| `trainQA(question, answer)` | Trains one question and answer in the model's own chat template, with four phrasings of the question. Returns the last loss, or `NaN` when the input is too short to train on. |
| `trainText(text)`, `trainFile(path)` | Trains raw text without a chat template. Returns the last loss. |
| `lastSteps()` | Passes the last training call ran: `stepsQa` / `stepsText`, or fewer when it stopped early. |
| `save()`, `adapterPath()`, `adapters()` | Writes the checkpoint; its path; the live adapter set. |
| `chat`, `resetHistory`, `history`, `sessionId`, `runInteractive` | As in `LocalChat`, with the current adapter weights applied. |
| `close()` | Evicts the session and releases the training handler. |

For factual recall prefer `trainQA`: an instruction-tuned model learns the answer in the template it
is asked in.

## Train with LoraTrainer, serve with LocalChat

```java
try (LoraTrainer trainer = LoraTrainer.open(modelPath, adapterPath, 8, 16f, 1e-4)) {
    float loss = Float.MAX_VALUE;
    for (int iter = 1; iter <= 30 && loss > 1.2f; iter++) {
        loss = trainer.trainQaPair("What is the name of the AI assistant?", "Orion",
                ChatModelType.fromPath(modelPath.toString()), 1);
    }
    trainer.save();
}

try (LocalChat chat = LocalChat.builder(modelPath).loraPlay(adapterPath).build()) {
    String reply = chat.chat("What is the name of the AI assistant?");
}
```

Stop on a loss target rather than after a fixed count. The targets the cookbook uses:

| Mode | Loss target | Effect |
|---|---|---|
| Q&A (`trainQaPair`) | below 1.2 | Recall of a single fact. |
| Raw text (`trainRawText(text, 1, 128)`) | below 1.8 | Vocabulary of the passage appears in completions; a weaker signal than Q&A. |

The full `LoraTrainer` API, including the `train...Until` variants that run the loop for you, is in
[Chapter 4.6](#ch-4-6); hyperparameter advice is in [Chapter 4.3](#ch-4-3).

## Tests

```bash
mvn test -pl lora-tuner -am    # every test, on the default model
```

`LoRATunerTest` checks the builder guards and defaults without a model, and on the default model
([Chapter 14.5](#ch-14-5)): input validation, a finite training loss, early stopping (`earlyStop`,
`lastSteps()`), a chat reply, a new session on reset, and the adapter file written by `save()`. Each
test trains into a temporary adapter file, so an adapter left beside the model is never loaded.
`LoraTrainThenPlayTest` trains a Q&A fact and a raw-text passage with `LoraTrainer`, saves each
adapter and checks the greedy reply of a fresh `LocalChat` that plays it. On a CPU the training tests
take about 20 minutes with TinyLlama 1.1B.
