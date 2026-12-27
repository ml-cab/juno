(ch-1-3)=
# 1.3. Quickstart: JVM Embedding

Embed Juno directly in a JVM application instead of running it as a standalone process. Import
the BOM, then use the `JunoPlayer` facade for in-process inference.

## Maven BOM (`juno-bom`)

Import one POM so every `cab.ml` module shares the same version:

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>cab.ml</groupId>
      <artifactId>juno-bom</artifactId>
      <version>0.1.2</version>
      <type>pom</type>
      <scope>import</scope>
    </dependency>
  </dependencies>
</dependencyManagement>

<dependencies>
  <dependency>
    <groupId>cab.ml</groupId>
    <artifactId>juno-player</artifactId>
    <!-- version comes from juno-bom -->
  </dependency>
</dependencies>
```

### Runnable jar versus library jar

After `mvn package`, `juno-player/target/` contains:

- `juno-player-0.1.2.jar`: normal thin classpath artifact for dependents (compose with BOM-managed modules).
- `juno-player-0.1.2-shaded.jar`: fat jar with `Main-Class: cab.ml.juno.player.ConsoleMain`. The `./juno` launcher selects this shaded jar when present.

Keyword and vector search, rank fusion and reranking in the same JVM come with `cab.ml:retrieval` ([Chapter 5.7](#ch-5-7)).

Complete applications built this way are in the cookbook ([Part 14](#ch-14-1)).

## In-process facade (`JunoPlayer`)

Loads the GGUF and builds an in-process `LocalInferencePipeline`, `GenerationLoop`, and
`RequestScheduler` (the same wiring `./juno local` uses):

```java
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.Flow;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

try (JunoPlayer player = JunoPlayer.builder(Path.of("/path/to/model.gguf"))
        .nodeCount(3)
        .useGpu(true)
        .samplingParams(SamplingParams.defaults().withMaxTokens(128).withTemperature(0.7f))
        .build()) {

    var messages = List.of(ChatMessage.user("Explain JDK virtual threads in one sentence."));
    var result = player.chat(messages);
    System.out.println(result.text());

    Flow.Publisher<String> pieces = player.streamPublisher(messages);
    pieces.subscribe(new Flow.Subscriber<>() {
        Flow.Subscription s;
        public void onSubscribe(Flow.Subscription s) {
            this.s = s;
            s.request(Long.MAX_VALUE);
        }
        public void onNext(String t) {
            System.out.print(t);
        }
        public void onError(Throwable e) {
            e.printStackTrace();
        }
        public void onComplete() {
            System.out.println();
        }
    });

    float[] vec = player.embed(messages); // length = model hidden dim (last RMS hidden before LM head)
    float[] unit = player.embed("plain text"); // mean-pooled, unit length, as POST /v1/embeddings

    // Optional OpenAI-compatible REST server on port 8080:
    var api = player.startApiServer(8080);
    Runtime.getRuntime().addShutdownHook(Thread.ofVirtual().unstarted(api::stop));
}
```

### Builder options

| Builder method | Same as | Notes |
|---|---|---|
| `nodeCount(N)` | `--nodes` | In-process shards |
| `useGpu(bool)` | `--cpu` (inverted) | |
| `samplingParams(p)` | `--temperature`, `--top-k`, ... | Default for every request the player sends |
| `loraPlayPath(path)` | `--lora-play` | |
| `byteOrder(s)` | `--byteOrder` | |
| `threads(N)` | `--threads` | CPU matmul threads for the whole JVM |
| `parallel(N)`, `batchWindowMs(M)` | `--parallel`, `--batch-window-ms` | See [Chapter 13.1](#ch-13-1) |
| `prefillBatch(N)` | `--prefill-batch` | Unset: sized from free VRAM on a GPU, as in local mode |
| `speculativeDecode(opts)` | `--spec-type` and its flags | See [Chapter 13.8](#ch-13-8) |
| `contextShift(bool)` | `--context-shift` | See [Chapter 13.3](#ch-13-3) |
| `sessionDir(path)` | `--session-dir` | Enables `player.sessions().save(id)`, `.restore(id)`, `.delete(id)`; see [Chapter 13.4](#ch-13-4) |
| `maxBiasEntries(N)`, `maxChoices(N)`, `choicesStream(s)` | `--max-bias-entries`, `--max-choices`, `--choices-stream` | Limits for token bias and several choices, on the player's calls and on `startApiServer()` |

`player.chat(messages, params)` sends one request with its own `SamplingParams` (the builder's stay the
default for every other call), for example a token bias:
`SamplingParams.defaults().withLogitBias(Map.of(tokenId, -100f))` bans `tokenId` from the reply. A bias
naming a token outside the model's vocabulary, or more entries than `maxBiasEntries`, throws
`IllegalArgumentException`.

`player.choices(messages, n, params)` returns `n` independent answers to the same prompt, in order;
with a seed `s` in `params`, answer `i` equals `chat(messages, params.withSeed(s + i))`. The answers run
concurrently, batched up to `parallel(N)`; `n` above `maxChoices` throws `IllegalArgumentException`.

The CPU integer kernels need `--add-modules jdk.incubator.vector` on the embedding JVM's command
line; without it the float kernels run, with the same results and lower throughput. Add
`--enable-native-access=ALL-UNNAMED` as well: the native CPU kernels load a library ([Chapter 13.7](#ch-13-7)).

On an embedding model (`bert`, `nomic-bert`, [Chapter 5.5](#ch-5-5)) the same builder loads the encoder:
`player.isEmbeddingModel()` is true, `embed(String)` returns the model's unit-length vector with its own
pooling, `startEmbeddingApiServer(port)` serves `/v1/embeddings`, and `chat()`, `streamPublisher()`,
`embed(messages)`, `scheduler()` and `startApiServer()` throw `UnsupportedOperationException` naming the model.

## `Flow.Publisher` from `TokenConsumer` (`PublisherTokenConsumer`)

For custom scheduling that does not go through `JunoPlayer.streamPublisher`, wrap any
`RequestScheduler` submission:

```java
import java.util.List;
import java.util.concurrent.Flow;

import cab.ml.juno.coordinator.InferenceRequest;
import cab.ml.juno.coordinator.PublisherTokenConsumer;
import cab.ml.juno.coordinator.RequestPriority;
import cab.ml.juno.coordinator.RequestScheduler;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

void stream(RequestScheduler scheduler, String modelId, SamplingParams params) {
    InferenceRequest req = InferenceRequest.of(modelId,
            List.of(ChatMessage.user("Hello")), params, RequestPriority.NORMAL);
    PublisherTokenConsumer bridge = new PublisherTokenConsumer();
    Flow.Publisher<String> pub = bridge.publisher();
    scheduler.submit(req, bridge).whenComplete((r, e) -> bridge.finish());
    // subscribe to pub ...
}
```

## Java HTTP client (`JunoHttpClient`)

Talk to a sidecar started with `./juno local ... --api-port 8080` (or
`JunoPlayer.startApiServer`):

```java
import java.net.URI;
import java.util.List;
import java.util.concurrent.Flow;

import cab.ml.juno.player.JunoHttpClient;
import cab.ml.juno.tokenizer.ChatMessage;

var http = new JunoHttpClient(URI.create("http://localhost:8080"));

// Native blocking inference (/v1/inference)
String text = http.blockingInference("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        List.of(ChatMessage.user("Ping")), 64);

// Native SSE (/v1/inference/stream): publisher emits decoded token pieces from JSON events
Flow.Publisher<String> nativeStream = http.streamingInference(null,
        List.of(ChatMessage.user("Stream ping")), 32);

// OpenAI-compatible blocking + SSE (/v1/chat/completions)
String openAiText = http.blockingOpenAiChat("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        List.of(ChatMessage.user("Ping")), 64, 0.7f);
Flow.Publisher<String> openAiSse = http.streamingOpenAiChat("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        List.of(ChatMessage.user("Stream")), 32, 0.7f);
```

`JunoHttpClient` also carries the session and context-shift extensions:
`http.withSession(id)` sends `x_juno_session_id` on every chat request,
`http.withContextShift(true)` sends `x_juno_context_shift`, and `saveSession(id)`,
`restoreSession(id)` and `deleteSession(id)` call the session endpoints of
[Chapter 13.4](#ch-13-4).

## See also

- [Chapter 4.6 -- Programmatic API](#ch-4-6)
- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)
- [Chapter 1.2 -- Quickstart: Local Player](#ch-1-2)

---

[<- 1.2 Quickstart: Local Player](#ch-1-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [1.4 Supported Models ->](#ch-1-4)