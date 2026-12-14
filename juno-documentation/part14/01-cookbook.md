(ch-14-1)=
# 14.1. Cookbook

The cookbook is a set of small, complete applications built on Juno. It lives in its own public
repository, [`juno-cookbook`](https://github.com/ml-cab/juno-cookbook), as one Maven project with
one module per showcase. Each module consumes Juno the way an application does: it imports
`juno-bom` and depends on the published `cab.ml` artifacts, with no access to Juno's sources or
test fixtures. Copying a module out of the cookbook is a valid way to start a project.

| Module | Chapter | What it shows | Needs at run time |
|---|---|---|---|
| `local-chat` | [14.2](#ch-14-2) | A GGUF model loaded into the application's own JVM; multi-turn chat with KV-cache reuse; a LoRA adapter applied at inference | a GGUF model |
| `lora-tuner` | [14.3](#ch-14-3) | LoRA fine-tuning in the application's own JVM, then chat with the trained adapter; training and serving in two separate model loads | a GGUF model |
| `spring-proxy` | [14.4](#ch-14-4) | A Spring Boot service in front of a running Juno API server: byte-for-byte forwarding of the REST API, blocking and streaming, plus one typed endpoint through `JunoHttpClient` | a Juno API server |
| `private-rag` | [14.6](#ch-14-6) | Questions over a folder of documents in one JVM: retrieval with an embedding model, a reranker, rank fusion, and a chat model answering as JSON that cites the passages it used | an embedding model, a reranker, a GGUF chat model |
| `adapter-router` | [14.5](#ch-14-5) | A Spring Boot service in front of one Juno server per LoRA adapter: each chat request goes to the adapter whose profile is nearest by an embedding model, or to the base model; an optional semantic answer cache | Juno API servers, adapter profiles, an embedding model |
| `ticket-triage` | [14.7](#ch-14-7) | Support tickets sorted into queues in one JVM: routing by the nearest labelled examples, near-duplicates and topics of a batch, and a chat model's vote held to the queue names by a logit bias, with disagreements sent to a person | an embedding model, a GGUF chat model |

The first two run the model in process (the same wiring as `./juno local`, [Chapter 3.3](#ch-3-3));
`spring-proxy` talks to Juno over HTTP and loads no model itself; `adapter-router` loads only an
embedding model and talks to Juno over HTTP. The model the first two are tested on
comes from Juno's model store ([Chapter 3.11](#ch-3-11)).

## Requirements and build

JDK 25+ and Maven 3.8+, as for Juno itself ([Chapter 1.1](#ch-1-1)). No GPU is required; `local-chat`
uses CUDA when it is available and falls back to the CPU.

```bash
git clone https://github.com/ml-cab/juno-cookbook.git
cd juno-cookbook
mvn clean verify                                       # every module, every test
mvn test -Djuno.test.model.id=moondream2               # the model tests on the other model of Juno's list
mvn test -Djuno.test.model=/path/to/model.gguf         # ... or on a file of your own
```

Every test runs; none is skipped. The tests that load a model run on the default model,
`tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`, from `~/.cache/juno/models`: the first build on a
machine downloads it from Hugging Face (637 MiB) and verifies its SHA-256 ([Chapter 3.11](#ch-3-11)).
On a CPU, `local-chat` takes minutes and `lora-tuner` about 20 minutes; `mvn clean verify -pl
local-chat,spring-proxy` leaves out the training.

## Juno version and runtime flags

The root `pom.xml` sets the Juno release every module builds against (`juno.version`, `0.1.3`) and
imports `juno-bom` at that version, as described in [Chapter 1.3](#ch-1-3). To build the cookbook
against a local Juno checkout, run `mvn install -DskipTests` in the checkout, then build the
cookbook with `-Djuno.version=<its version>`.

The tests run with Juno's runtime flags, `--add-modules jdk.incubator.vector
--enable-native-access=ALL-UNNAMED` (property `juno.jvm.flags`). An application that embeds Juno
passes the same flags to `java`: without the Vector API module, CPU matrix multiplication takes the
slower float-activation path ([Chapter 13.7](#ch-13-7)).

## Artifacts

| Coordinates | Packaging |
|---|---|
| `cab.ml:juno-cookbook` | parent POM |
| `cab.ml.cookbook:local-chat` | jar |
| `cab.ml.cookbook:lora-tuner` | jar |
| `cab.ml.cookbook:spring-proxy` | executable Spring Boot jar |
| `cab.ml.cookbook:adapter-router` | executable Spring Boot jar |
| `cab.ml.cookbook:private-rag` | jar |
| `cab.ml.cookbook:ticket-triage` | jar |

The cookbook artifacts are not part of `juno-bom` and are not published; build them from the
repository.
