(ch-14-5)=
# 14.5. Model Store

Module `model-store` of the cookbook ([Chapter 14.1](#ch-14-1)). It is the list of models the
showcases are tested on and the code that puts one on disk: the model-backed tests of
`local-chat` and `lora-tuner` take their model from it, and an application can use it the same
way. The hardware validation kit ([Chapter 8.3](#ch-8-3)) uses the same list, the same model
directory and the same `verified.json`, so a model either one downloaded serves both.

## Concepts

| Concept | What it is |
|---|---|
| Model repository | A place models are downloaded from. Each has an id, a title and a base URL. The default repository is `HF`, the Hugging Face Hub at `https://huggingface.co`. A model is checked out of it at `<url>/<repo>/resolve/<revision>/<file>`. |
| Supported model | A model the showcases are tested on: one file in a named repository, pinned to a commit (`revision`), a size and a SHA-256, so every machine runs on byte-identical weights. |
| Default model | The model used when none is named: `tinyllama-1.1b`, the file `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (TinyLlama 1.1B Chat, Q4_K_M, 637 MiB). |

The list ships inside the module as `models.json`:

| Id | Model | Repository |
|---|---|---|
| `tinyllama-1.1b` (default) | TinyLlama 1.1B Chat Q4_K_M | `HF` |
| `qwen2.5-3b` | Qwen2.5-3B Instruct Q4_K_M | `HF` |
| `phi-3.5-mini` | Phi-3.5-mini Instruct Q4_K_M | `HF` |
| `mistral-7b` | Mistral 7B Instruct v0.1 Q4_K_M | `HF` |
| `qwen3-1.7b` | Qwen3-1.7B Q4_K_M | `HF` |
| `moondream2` | moondream2 Q5_K (vision, llamafile) | `HF` |

A catalog is rejected when it lists a model or repository twice, when a model names a repository
that is not listed, when a SHA-256 is not 64 hexadecimal digits, or when the default model or
repository is not listed.

## The model directory and verified.json

Models live in one directory, `~/.cache/juno/models/kit` unless `-Djuno.models.dir=<dir>` names
another. Its `verified.json` holds:

| Field | Content |
|---|---|
| `defaultRepository`, `defaultModel` | The catalog's defaults. |
| `repositories` | Every repository by id, with its title and URL. |
| `models` | Every supported model by id, with its repository, file name, size, SHA-256 and checkout URL. |
| `files` | Every file hashed so far, by absolute path, with the size and modification time it was hashed at. |

A file is hashed once: while its size and modification time match its `files` entry, the stored
hash is used. A supported model is verified on the machine when a `files` entry of its file name
carries its SHA-256. The kit and the cookbook merge into the file rather than replace it: a model
the other one listed stays.

## API

```java
ModelStore store = ModelStore.open();                    // ~/.cache/juno/models/kit, bundled catalog
Path tiny = store.ensureDefault(System.out);             // TinyLlama, verified, downloaded if missing
Path qwen = store.ensure(store.catalog().byId("qwen2.5-3b"), System.out);
```

| Method | Description |
|---|---|
| `ModelStore.open()` | The store at `defaultDir()` with the bundled catalog, downloading over HTTPS. |
| `ModelStore.defaultDir()` | `-Djuno.models.dir`, else `~/.cache/juno/models/kit`. |
| `present(model)` | The file in the directory when its name and size match, else `null`; hashes and writes nothing. |
| `ensure(model, out)` | The file when its SHA-256 matches; otherwise downloads it from the model's repository and checks the download, which is deleted and reported as an `IOException` when its hash differs. Progress lines go to `out`. |
| `ensureDefault(out)` | `ensure` for the catalog's default model. |
| `ModelCatalog.bundled()` | The catalog: `models()`, `repositories()`, `byId(id)`, `defaultModelEntry()`, `checkout(model)`. |

## How the tests use it

`local-chat` and `lora-tuner` resolve their model in this order:

| Property | Effect |
|---|---|
| `-Djuno.test.model=<file>` | That file, used as given; the build fails when it does not exist. |
| `-Djuno.test.model.id=<id>` | That supported model, verified and downloaded if missing. |
| neither | The default model, verified and downloaded if missing. |

A model that cannot be found, downloaded or verified fails the tests that need it; they are never
reported as skipped. The first build on a machine therefore downloads the default model (637 MiB).

## Tests

`mvn test -pl model-store` needs no network: a local HTTP server stands in for the repository. The
tests check the bundled catalog (defaults, a pinned Hugging Face checkout URL for every model) and
its rejection rules, and that the store uses a verified file without downloading, replaces a file
with the wrong hash by a verified download, refuses and deletes a download with the wrong hash,
writes every supported model into `verified.json`, reads the file's earlier path-keyed form without
hashing again, and keeps the models another tool listed.
