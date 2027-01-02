(ch-3-9)=
# 3.9. Models: Hugging Face, Chat Templates, Inspection

## Downloading from the Hugging Face Hub (`--hf`)

`--hf org/repo[:quant]` resolves a Hugging Face Hub repository to a local GGUF and uses it as the
model path:

```bash
# Default quant preference (Q4_K_M when present, else the first .gguf asset)
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF

# Explicit quant
./juno local --hf TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q8_0

# Works on cluster and lora too
./juno cluster --hf org/repo:Q4_K_M
./juno lora --hf org/repo
```

- Downloads go to `~/.cache/juno/models/<org>_<repo>/` (the model directory of [Chapter 3.11](#ch-3-11):
  `-Djuno.models.dir` or `JUNO_MODELS_DIR` moves it), not to the project's `models/` folder.
- An interrupted download resumes (HTTP `Range`); a cached file whose ETag still matches the
  remote asset is reused without downloading again.
- Passing both `--hf` and `--model-path` is allowed only when they resolve to the same file;
  otherwise startup fails with an error rather than silently preferring one.
- The fetcher is the JDK's `HttpClient` talking to the public Hub HTTP API; no Python is involved.
- With `--hf` the launcher cannot measure the model before it starts, so the heap falls back to
  `4g`; pass `--heap` for a large model.

## Chat templates

Every text request is formatted into a model-ready prompt before tokenization. Juno picks the
template in this order:

1. **The GGUF's own template.** When the file carries `tokenizer.chat_template`, Juno renders it
   with a restricted Jinja-subset engine: the messages loop, role and content access,
   `if`/`elif`/`else`, `and`/`or`/`not`, string concatenation, the `trim` filter,
   `bos_token`/`eos_token`, and Jinja's default whitespace handling around block tags. This covers
   the Llama 3, Phi-3 and ChatML style templates found in real files.
2. **The named template.** If the file has no template, or it fails to parse or to render a
   validation conversation, Juno uses its named template for the model family (detected from the
   file name or model id; ChatML for unrecognised names). This fallback is silent and never blocks
   generation.

Named templates: Llama 3, ChatML (Qwen2 / Qwen2.5), Qwen3, DeepSeek-R1, Phi-3, Mistral, Gemma, TinyLlama, and a
vision (moondream) template.

**DeepSeek-R1-Distill files.** Their own template uses `set` and `namespace`, which the engine above does
not support, so they render with the DeepSeek-R1 named template. A file that declares the
`deepseek-r1-qwen` pre-tokenizer gets it whatever the file is called; otherwise a file name containing
`DeepSeek-R1` or `R1-Distill` selects it. Two revisions of the published template exist in GGUF files,
and Juno follows the file: the current one ends the prompt with `<think>` and a newline, so the reply
starts inside its reasoning; the earlier one ends at the assistant piece. An earlier reply in the
conversation is sent without its reasoning (only what follows its last `</think>`), as the template defines.

The `local` and `cluster` REPLs and their REST APIs use this order. `juno lora` training and
`--lora-play` always use the named template, because train-time and inference-time formatting must
match for an adapter to recall what it learned; the LoRA REPL prints a one-line notice when it
ignores an embedded template.

**Turn boundaries.** Generation always ends at the first chat turn marker, and the marker is never
returned; see [Chapter 5.2](#ch-5-2).

## Inspecting a file (`gguf-info`)

`gguf-info` prints every metadata key and value (alphabetical), how the vocabulary is cut and merged
(below), and every tensor's name, shape and quantization type (declaration order) as plain text. It reads no tensor data, so it is fast on
large files. A tensor type Juno cannot decode is printed as `UNKNOWN (unsupported by this reader)`
with its GGUF type number.

```bash
./juno gguf-info --model-path /path/to/llava-v1.5-7b-Q4_K.gguf \
                 --mmproj-path /path/to/llava-v1.5-7b-mmproj-Q4_0.gguf

# Positional arguments also work
./juno gguf-info /path/to/model.gguf /path/to/mmproj.gguf
```

Use it instead of guessing a model's layout from a model card. Keys worth reading before reporting
a problem: `general.architecture` (which handler loads the file, see [Chapter 1.4](#ch-1-4)),
`tokenizer.ggml.model` and `tokenizer.ggml.pre` (below), `<arch>.attention.sliding_window`
([Chapter 13.3](#ch-13-3)) and `tokenizer.chat_template`.

## Pre-tokenizer splits (`tokenizer.ggml.pre`)

A byte-level BPE vocabulary (`tokenizer.ggml.model = gpt2`) is built over text that was first cut
into pre-tokens by a fixed pattern, and its merges only ever join characters inside one of them.
`tokenizer.ggml.pre` names that pattern, and Juno applies it: text is cut into pre-tokens first,
and each one is merged on its own. Without the split, whitespace runs and digit groups merge in
ways the model never saw in training, and nothing about a wrong but valid token sequence fails
visibly.

| Declared value | What Juno does |
|---|---|
| `qwen2` | Applies that split: one piece per digit, after putting the text in Unicode normal form C, as the published tokenizers do. Qwen2.5, Qwen3 and Qwen3-Coder files declare it |
| `deepseek-r1-qwen` | The same as `qwen2` (the same vocabulary, merges, normalization and split; only the special pieces differ). DeepSeek-R1-Distill-Qwen files declare it |
| `llama-bpe` | Applies that split: digits grouped up to three. Llama 3 family files declare it |
| `modern-bert` | Applies GPT-2's split: digit runs stay whole, a run starts with at most one space. The vocabulary's added pieces for runs of spaces are cut out first. The ModernBERT reranker declares it |
| `default`, or no key, on a `phi2` file | Applies GPT-2's split, since a Phi-2 file holds GPT-2's vocabulary and does not say so. Its added pieces for runs of spaces and of tabs are cut out first. Phi-2 and moondream2 are such files |
| `default`, or no key, on any other file | No split; text is merged one segment at a time. The load line says so |
| anything else | **Refused at load**, with an error naming the declared value and listing the implemented ones |

The refusal is deliberate: tokenizing under a split that was never checked produces token
sequences the model was not trained on. A SentencePiece vocabulary carries no pre-tokenizer split
(its word boundaries come from the `▁` prefix), so the key is not consulted for one.

## Special pieces in a text

A piece that the file declares a control token (`tokenizer.ggml.token_type` 3) is one token wherever it is written in a
text, as the model's own tokenizer does it: `<|eot_id|>`, `<image>`, `[PAD]`. So is an unknown or an added piece of the form
`<...>`. `<s>`, `</s>`, `<start_of_turn>` and `<end_of_turn>` are the exception ([Chapter 13.9](#ch-13-9)).

## Merge order of a SentencePiece vocabulary

A SentencePiece vocabulary (`tokenizer.ggml.model = llama`) merges the pair whose joined piece has the
highest score in `tokenizer.ggml.scores`. Some converted files, the common TinyLlama 1.1B Chat GGUFs
among them, carry a zero for every score and keep the order only in `tokenizer.ggml.merges`. Juno then
ranks by that list, which gives the same tokens as the scores the model was trained with.

| In the file | What Juno does |
|---|---|
| any score that is not zero | Ranks merges by score; a merges list is ignored |
| every score zero, and a merges list | Ranks merges by the list |
| every score zero, no merges list | Merges the leftmost pair first. The tokens can differ from the ones the model was trained on; prefer another conversion of the model |

The load line and `gguf-info` say which of the three applies to a file.

A SentencePiece text always starts with the word-boundary mark `▁`, and a text that starts with a space
with one more. `tokenizer.ggml.add_space_prefix = false` is not followed: files that declare it, Mistral 7B
v0.1 among them, are conversions of models whose own tokenizer adds the mark. The load line and
`gguf-info` say so for such a file.

## See also

- [Chapter 1.4 -- Supported Models](#ch-1-4)
- [Chapter 3.2 -- Flags](#ch-3-2)
- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)

---

[<- 3.8 Diagnostics and Tracing](#ch-3-8) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.10 Health Monitor ->](#ch-3-10)
