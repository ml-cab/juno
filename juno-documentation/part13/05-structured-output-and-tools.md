(ch-13-5)=
# 13.5. Structured Output and Tools

## Constrained decoding

A grammar restricts which tokens the model may produce: before each token is sampled, every token
that would break the grammar is masked out, and only then are temperature, top-k and top-p
applied. A reply under a grammar is therefore always well formed, whatever the model would have
preferred. Without a grammar, sampling is unchanged.

| Source | Scope | How |
|---|---|---|
| `response_format: {"type": "json_object"}` | One request | Any JSON object |
| `response_format: {"type": "json_schema", "json_schema": {...}}` | One request | JSON matching the schema (supported subset below) |
| `x_juno_grammar` | One request | Raw GBNF |
| `--grammar-file PATH` | Every request without its own grammar, and the REPL | GBNF file |
| `--json-schema-file PATH` | Every request without its own grammar, and the REPL | JSON Schema file |

`response_format: {"type": "text"}` (or no `response_format`) leaves a request unconstrained even
when a server-wide grammar file is set. `--grammar-file` and `--json-schema-file` are mutually
exclusive. LoRA training ignores both and prints a warning.

**GBNF** is a grammar notation of named rules. A grammar that only allows "yes" or "no":

```
root ::= "yes" | "no"
```

```bash
./juno local --model-path model.gguf --grammar-file yes-no.gbnf
./juno local --model-path model.gguf --json-schema-file schema.json --api-port 8080
```

### Supported JSON Schema subset

| Supported | Refused (HTTP 400 on the API, startup error for the CLI file) |
|---|---|
| `object`, `array`, `string`, `number`, `integer`, `boolean`, `null` | `$ref` |
| `enum`, `const` | `oneOf`, `anyOf`, `allOf` |
| `properties`, `required` | `pattern`, `format` |
| Nested objects and arrays | Numeric, length and item bounds |
| | `additionalProperties` schemas, type unions |

Object keys are emitted in the schema's key order. A schema using a refused keyword is rejected
whole rather than enforced partly: a reply that silently ignores part of its schema would look
valid and be wrong.

### Combinations

`x_juno_grammar` cannot be combined with `json_object` / `json_schema`, and `tools` cannot be
combined with any of them or with `--grammar-file`; each such request answers HTTP 400.

## Function calling (`tools`, `tool_choice`)

`POST /v1/chat/completions` accepts OpenAI function tools. Juno describes the tools to the model
in its chat template, and parses the model's tool-call blocks (or a bare JSON object) into
`message.tool_calls`. Juno does **not** execute tools: the client runs them and continues the
conversation with `role: tool` messages carrying `tool_call_id`, and with the earlier assistant
message's `tool_calls` replayed.

| `tool_choice` | Behaviour |
|---|---|
| `none` | Never returns `tool_calls` |
| `auto` (default when `tools` is set) | The model decides |
| `required` | The reply must be a tool call; enforced by a grammar built from the tool schemas |
| `{"type": "function", "function": {"name": "..."}}` | The reply must call that function; enforced the same way |

**Templates.** Llama 3, ChatML (Qwen2 / Qwen2.5) and Qwen3. Phi-3, Mistral, Gemma, TinyLlama and
the vision template cannot express tools, and a request with `tools` on them answers HTTP 400
rather than being answered without its tools. `/v1/vision/chat` does not honour `tools`.

**Streaming.** When `tools` is set and `tool_choice` is not `none`, an SSE response waits until
generation finishes, then emits either `delta.tool_calls` or the full content.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3-8b",
    "tool_choice": "required",
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
          "type": "object",
          "properties": { "city": { "type": "string" } },
          "required": ["city"]
        }
      }
    }],
    "messages": [{"role": "user", "content": "Weather in Boston?"}]
  }'
```

## Where it applies

Grammars and tools work with `--parallel` batches, `--schedule continuous`, `--lora-play` and on
any backend, since masking happens in the sampler. Each constrained request records a
`juno.GrammarConstrained` JFR event.

On a model that reasons first (DeepSeek-R1-Distill, see [Chapter 5.2](#ch-5-2)), the reasoning between `<think>`
and `</think>` is written without constraint, and the grammar or schema applies to the answer from `</think>`
on (Juno opens the reasoning in a constrained prompt whose template does not); a reply that runs out of tokens
inside its reasoning has an empty answer. Tool calling is refused with HTTP
400 on the DeepSeek-R1 template, as on every template that has no tool format.

## See also

- [Chapter 5.2 -- OpenAI-Compatible API](#ch-5-2)
- [Chapter 5.3 -- Error Handling](#ch-5-3)
- [Chapter 3.2 -- Flags](#ch-3-2)

---

[<- 13.4 Sessions](#ch-13-4) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [13.6 GPU Tuning ->](#ch-13-6)
