(ch-14-5)=
# 14.5. Adapter Router

Module `adapter-router` of the cookbook ([Chapter 14.1](#ch-14-1)). A Spring Boot 3.5 service in front
of several Juno servers, one per LoRA adapter plus one for the base model. It reads the adapters'
profiles ([Chapter 4.3](#ch-4-3)), embeds each chat request with the same embedding model, and
forwards the request to the server of the adapter whose profile is nearest; below a cosine floor the
base model answers. An optional semantic answer cache returns an earlier answer to a prompt that
means the same.

```
client --> adapter-router (:8080) --> Juno + billing.lora  (:8082)
                 |                --> Juno + cooking.lora  (:8083)
                 | embedding      --> Juno + hardware.lora (:8084)
                 | model in JVM   --> Juno, base model     (:8081)  below the floor
```

## Preparing the adapters

Train each adapter with a profile, using one embedding model for all of them:

```bash
./juno lora --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --lora-path billing.lora \
  --profile-model all-minilm-l6-v2
you > /train-file-qa billing-qa.json
you > /save                     # writes billing.lora and billing.profile.json
```

Then serve each adapter, and the base model, from its own process:

```bash
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8081
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --lora-play billing.lora --api-port 8082
```

Each process holds its own copy of the base model: N adapters cost N + 1 times the model's memory.

**Or one process for every adapter** (`router.routing=per-request`): a single Juno server loads all
the adapters with `--lora-serve` and plays the one each request names ([Chapter 4.4](#ch-4-4)); the
router names it in `x_juno_loras`, and sends none for the base model. One copy of the base model:

```bash
./juno local --model-path models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --api-port 8081 \
  --lora-serve billing=billing.lora,cooking=cooking.lora,hardware=hardware.lora
```

The adapter names must be the router's adapter names. A request that already sets `x_juno_loras`
answers `400`: the router chooses the adapter.

## Configuration

| Property | Default | Meaning |
|---|---|---|
| `router.routing` | `processes` | How a request reaches its adapter: `processes` (one Juno server per adapter, `router.adapters[i].url`) or `per-request` (one `--lora-serve` server, `router.serve-url`). Any other value stops the router at startup. |
| `router.serve-url` | none | `per-request` only: the Juno server started with `--lora-serve` (also answers the base route) |
| `router.encoder` | `all-minilm-l6-v2` | The embedding model the adapters were profiled with: an id of Juno's model list (downloaded and verified when missing) or a GGUF path |
| `router.floor` | `0.27` | Below this cosine to every profile, the base model answers |
| `router.cache-threshold` | `0` (off) | Cosine at or above which a cached answer of the same route is returned |
| `router.cache-entries` | `1000` | Cache size; the oldest entry goes first |
| `router.base-url` | `http://localhost:8081` | The base model's Juno server |
| `router.adapters[i].name`, `.profile`, `.url` | none | Each adapter: its name, its `.profile.json`, its Juno server (`url` only with `processes`) |

The router refuses to start when a profile is not a profile, when two adapters share a name, when an
adapter is named `base`, or when the profiles come from different embedding models or from another
model than `router.encoder`: vectors of different models do not compare.

## Endpoints

| Method | Path | Behaviour |
|---|---|---|
| POST | `/v1/chat/completions` | Routed on the last user message (its first 200 words), then forwarded unchanged; blocking JSON or SSE. Headers: `X-Juno-Adapter` (the adapter or `base`), `X-Juno-Adapter-Cosine`, `X-Juno-Cache` (`hit`, `miss` or `off`). |
| POST | `/router/route` | `{"text": ...}` answers the decision, `{"adapter", "cosine", "floor", "scores"}`, without calling a model. |

A request without a user message with text answers `400`; an unreachable Juno server `502`. Streaming
requests are never cached. The cache ignores sampling fields: two prompts that mean the same get the
same answer, which is why it is off by default.

## Choosing the floor

The default floor was measured with all-MiniLM-L6-v2 on the module's test adapters (billing, cooking,
hardware; 15 training questions each): held-out questions of the three topics scored 0.21 to 0.60
against their own adapter, and in every case their own adapter was the nearest; off-topic
questions scored at most 0.26. At 0.27, 28 of 30 held-out questions reach their adapter and every
off-topic one goes to the base model. The two ranges overlap, so no floor is exact. An adapter
trained on a broad topic has a wide spread: even some of its own training questions fall below the
floor, which its profile shows as a low `spread.p10`. Measure your own adapters with
`/router/route` and set `router.floor` between what they should and should not take.

## Tests

`mvn clean verify -pl adapter-router`: routing accuracy on the held-out questions (at least 27 of 30
at the default floor; the nearest profile right for all 30), off-topic fallback, refusal of a profile
from another embedding model, forwarding to stand-in Juno servers (blocking and streaming, one per
adapter and one `--lora-serve` server naming the adapter), and the cache on and off. The profiles are made from the test questions with `LoraProfiler`, so the tests
train no model; the embedding model comes from Juno's model store.
