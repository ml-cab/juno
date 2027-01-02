(ch-5-2)=
# 5.2. OpenAI-Compatible API

Pass `--api-port N` to any `local` or cluster invocation to start an OpenAI wire-compatible REST
server alongside the REPL. No changes are required to `GenerationLoop`, the scheduler, or any
node code; the API layer is a pure translation shim above `RequestScheduler`. Any client that
speaks the OpenAI Chat Completions wire format works against Juno with only a base-URL change,
no prompt reformatting, no adapter library, no glue code.

**Supported endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | Blocking or SSE streaming completion |
| `GET` | `/v1/models` | List loaded models |
| `GET` | `/v1/models/{model}` | Retrieve a single model |

**Request flow**

```{mermaid}
sequenceDiagram
    participant Client as Client<br/>(OpenAI SDK / LangChain / curl)
    participant OAH as OpenAiChatHandler
    participant OAA as OpenAiAdapter<br/>(static mapping)
    participant Sched as RequestScheduler
    participant GL as GenerationLoop

    Client->>OAH: POST /v1/chat/completions<br/>{model, messages, temperature, stream, ...}
    OAH->>OAH: deserialise OaiChatCompletionRequest (Jackson)
    OAH->>OAH: validate n, messages
    OAH->>OAA: build InferenceRequest + SamplingParams
    OAA-->>OAH: InferenceRequest

    alt stream=false (blocking)
        OAH->>Sched: submitAndWait(request)
        Sched->>GL: run generation
        GL-->>Sched: GenerationResult
        Sched-->>OAH: GenerationResult
        OAH-->>Client: ChatCompletion JSON
    else stream=true (SSE)
        OAH->>Sched: submit(request, TokenConsumer)
        loop per token
            Sched->>GL: next token
            GL-->>OAH: token
            OAH-->>Client: data: {"choices":[{"delta":{"content":"..."}}]}
        end
        OAH-->>Client: data: [DONE]
    end
```

**Quick verification:**

```bash
# Start local mode with API
./juno local --model-path /path/to/model.gguf --api-port 8080

# Blocking completion
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "What is Java?"}]
  }'

# Streaming completion
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Tell me a joke."}],
    "stream": true
  }'

# List models
curl http://localhost:8080/v1/models
```

**Request field mapping:**

| OpenAI field | Juno internal | Notes |
|---|---|---|
| `model` | `modelId` | First loaded model if omitted |
| `messages[].role` | `ChatMessage.role` | `system` / `user` / `assistant` / `tool` |
| `messages[].content` | `ChatMessage.content` | Text only; image content not supported (use `/v1/vision/chat`). Assistant `content` may be null when `tool_calls` is set |
| `messages[].tool_calls` | replayed into the prompt | Earlier assistant function calls |
| `messages[].tool_call_id` | | Accepted on `role=tool`; the result text is given to the model as a tool response |
| `temperature` | `SamplingParams.temperature` | 0.0–2.0; default 0.7. `0` selects greedy decoding |
| `top_p` | `SamplingParams.topP` | 0.0–1.0; default 0.9 |
| `max_completion_tokens` | `SamplingParams.maxTokens` | 1–32768; default 200 |
| `max_tokens` | `SamplingParams.maxTokens` | Deprecated alias; `max_completion_tokens` takes precedence |
| `min_tokens` | `SamplingParams.minTokens` | Default 0. Tokens the reply must contain before the model may end it; the model's end signals are held back until then (an explicit `stop` still applies). Above the maximum: HTTP 400 |
| `frequency_penalty` | `SamplingParams.repetitionPenalty` | Mapped: `1 + max(0, fp/2)` |
| `presence_penalty` | `SamplingParams.presencePenalty` | −2..2; subtracts from the logits of tokens already seen |
| `stop` | `SamplingParams.stopStrings` | A string or up to 4 strings; halts decode; `finish_reason=stop` |
| `seed` | `SamplingParams.seed` | Reproducible sampling when set |
| `stream` | route selection | `false`: blocking JSON; `true`: SSE |
| `n` | `choices[i]` | Default 1, up to `--max-choices` (default 16). Each choice is an independent request for the same prompt: with `seed` s, choice i uses seed s + i and equals a single request with that seed. `usage` counts the prompt once and sums the completions; `response_format`, tools and `logit_bias` apply per choice. Streaming chunks carry the choice `index`, ordered by `--choices-stream`; one `[DONE]` ends the stream. Above the maximum, or with `x_juno_session_id`: HTTP 400 (`param: n`). Choices run concurrently (batched up to `--parallel` on the static schedule) |
| `response_format` | grammar | Absent or `text`: unconstrained. `json_object` and `json_schema` constrain the reply; see [Chapter 13.5](#ch-13-5) |
| `tools`, `tool_choice` | tool prompt and parser | Function calling on Llama 3, ChatML (Qwen2 / Qwen2.5) and Qwen3 templates; see [Chapter 13.5](#ch-13-5) |
| `logit_bias` | `SamplingParams.logitBias` | Token id (as a string key) to a bias in -100..100, added to that token's logit after any grammar mask; -100 bans the token, and a positive bias never lifts a token a grammar, `response_format` or tool call has masked. HTTP 400 (`param: logit_bias`) for an id at or above the model's vocabulary size, a value out of range, or more entries than `--max-bias-entries` (default 300; `0` refuses any entry). Local and cluster mode, both schedules |
| `user` | | Ignored for client compatibility |

**Juno request extensions** (namespaced under `x_juno_*` to avoid OpenAI field conflicts):

| Field | Type | Default | Description |
|---|---|---|---|
| `x_juno_priority` | string | `NORMAL` | Scheduler priority: `HIGH` / `NORMAL` / `LOW` |
| `x_juno_session_id` | string | none | Stable session id (1 to 128 letters, digits, `-`, `_`, `.`). The session's KV is kept between turns, so each turn prefills only what is new, until `DELETE /v1/sessions/{id}`; it can be saved and restored. See [Sessions](#ch-13-4) |
| `x_juno_top_k` | integer | `50` | Top-K sampling cutoff (0 = disabled) |
| `x_juno_grammar` | string | none | Raw GBNF grammar. Cannot be combined with `json_object` / `json_schema` or with `tools` |
| `x_juno_context_shift` | boolean | server default | Continue past the context limit by dropping the oldest tokens; overrides `--context-shift`. See [Chapter 13.3](#ch-13-3) |
| `x_juno_loras` | | | The LoRA adapters this request runs with: `[{"name", "scale"}]`, names from `--lora-serve`, `scale` default `1.0`; omitted = none. HTTP 400 for an unknown name or a server without `--lora-serve` ([Chapter 4.4](#ch-4-4)) |
| `x_juno_disclosure` | boolean | `true` | EU AI Act Article 50 opt-out. `true` includes `x_juno_ai_disclosure` in the response; `false` omits it. Set `false` only for API-to-API integrations with no human end-user present. See [Chapter 9.7](#ch-9-7) |

**Turn boundaries.** Generation always ends at the first chat turn marker, whether or not `stop`
is set, and the marker itself is never returned. Markers are recognised both as decoded text and
by token id, since a role header is often a control token that decodes to nothing. Two kinds
count: turn-end markers (`</s>`, `<|endoftext|>`, `<|end|>`, `<|eot_id|>`, `<end_of_turn>`, `<｜end▁of▁sentence｜>`,
`<|im_end|>`) that a model emits as text instead of its end-of-sequence token, and turn-opening
role headers (`<|user|>`, `<|assistant|>`, `<|system|>`, `<|im_start|>`, `<|start_header_id|>`,
`<start_of_turn>`, `<｜User｜>`, `<｜Assistant｜>`) that a model emits when it runs past its own turn and starts writing the next
speaker's. The reply ends at the header, so only the real answer is returned and kept in the
conversation; `finish_reason` is `stop`. Mistral's `[INST]` is not treated as a boundary. There is
no opt-out: a reply that would legitimately contain one of these strings is cut at it.

**Reasoning.** A model that reasons before it answers (DeepSeek-R1-Distill, and Qwen3 when it writes a
`<think>` block) writes that text between `<think>` and `</think>`. Juno never returns it as the answer:
a blocking reply carries it in `message.reasoning_content` and the answer in `message.content`; a
streamed reply sends it as `delta.reasoning_content` chunks, then the answer as `delta.content` chunks.
The tags themselves are never returned, and `reasoning_content` is absent when the reply did not reason.
This holds for every choice of `n`, with sessions, on both schedules and in cluster mode. A reply that
reaches `max_tokens` before `</think>` has an empty `content`; `max_tokens` counts both parts.
`response_format`, a `grammar` and tool calls constrain the answer only: the reasoning is written freely,
and the constraint starts after `</think>`; when the model's template does not open the reasoning itself (the
earlier DeepSeek-R1 template ends at the assistant piece), Juno appends `<think>` to a constrained prompt, as the
current template does for every prompt. A conversation sent back keeps only each reply's answer,
since the DeepSeek-R1 template drops an earlier reply's reasoning. There is no switch: reasoning is
always kept apart.

**Function calling.** `tools` / `tool_choice` are honoured on chat completions for the Llama 3,
ChatML (Qwen2 / Qwen2.5) and Qwen3 templates; other templates (DeepSeek-R1 among them) answer HTTP 400. Juno parses the
model's tool-call blocks into `message.tool_calls` and does not execute functions: the client runs
them and continues with `role: tool` messages. `/v1/vision/chat` does not honour `tools`. Details
and an example are in [Chapter 13.5](#ch-13-5).

**Multi-turn conversation with KV-cache reuse:**

```python
SESSION_ID = "sess-my-conversation-001"

def chat(messages):
    return client.chat.completions.create(
        model="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        messages=messages,
        extra_body={"x_juno_session_id": SESSION_ID},
    ).choices[0].message.content

history = []
for user_input in ["My name is Alice.", "What is my name?"]:
    history.append({"role": "user", "content": user_input})
    reply = chat(history)
    history.append({"role": "assistant", "content": reply})
    print(reply)
```

**Response extension:** every response (blocking, and the first SSE chunk of a streaming
response) includes `x_juno_ai_disclosure`, a short text notice, unless the request set
`x_juno_disclosure` to `false`. This satisfies the EU AI Act Article 50 transparency
obligation: natural persons must be notified they are interacting with an AI system. See
[Chapter 9.7 -- EU AI Act Compliance](#ch-9-7) for the full analysis.

## See also

- [Chapter 5.1 -- Juno Native API](#ch-5-1)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 5.4 -- OpenAPI Spec](#ch-5-4)
- [Chapter 9.7 -- EU AI Act Compliance](#ch-9-7)

---

[<- 5.1 Juno Native API](#ch-5-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [5.3 Error Handling ->](#ch-5-3)
