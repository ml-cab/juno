(ch-14-4)=
# 14.4. Spring Proxy

Module `spring-proxy` of the cookbook ([Chapter 14.1](#ch-14-1)). A Spring Boot 3.5 service that
sits in front of a running Juno API server and forwards its REST API, so an existing Spring
application can offer Juno behind its own address, security and logging. It loads no model; the
model runs in the Juno process it forwards to.

```
client --HTTP--> spring-proxy (:8080) --HTTP--> Juno (./juno local ... --api-port 8081)
```

## Endpoints

| Method | Path | Behaviour |
|---|---|---|
| GET | `/ping` | Returns `OK`; answered by the proxy. |
| POST | `/v1/chat/completions` | Forwarded; blocking JSON or SSE, as the request's `stream` field asks ([Chapter 5.2](#ch-5-2)). |
| GET | `/v1/models`, `/v1/models/{model}` | Forwarded; model IDs may contain dots. |
| POST | `/v1/inference`, `/v1/inference/stream` | Forwarded; Juno's native blocking and SSE API ([Chapter 5.1](#ch-5-1)). |
| POST | `/v1/chat` | Typed sample: `{"model", "prompt", "maxTokens", "temperature"}` is sent through `JunoHttpClient.blockingOpenAiChat` and answered as `{"model", "text"}`. `maxTokens` defaults to 128 and `temperature` to 0.7. |

Forwarding is byte for byte through the JDK `HttpClient`: request and response bodies are streamed
unchanged, request and response headers are copied except the hop-by-hop ones, and the upstream
`Content-Type` decides whether the response is a JSON body or an event stream. OpenAI SDKs work
unchanged with `base_url` set to `http://<proxy>:8080/v1`. When Juno cannot be reached the proxy
answers `502` with `{"error":{"message":..., "type":"upstream_error"}}`.

Other Juno endpoints, such as `/v1/embeddings`, are not forwarded: add a mapping to
`JunoProxyController` for each one the service should expose.

## Configuration

| Property | Default | Description |
|---|---|---|
| `server.port` | `8080` | Port the proxy listens on. |
| `juno.upstream.url` | `http://localhost:8081` | Base URL of the Juno API server. |
| `juno.upstream.connect-timeout-ms` | `5000` | Connect timeout to Juno, milliseconds. |
| `juno.upstream.request-timeout-ms` | `300000` | Per-request timeout to Juno, streaming reads included, milliseconds. |

Set them in `application.properties`, as `--name=value` arguments or as environment variables
(`JUNO_UPSTREAM_URL`).

## Run

```bash
./juno local --model-path /path/to/model.gguf --api-port 8081       # in the juno checkout
mvn clean package -pl spring-proxy                                  # in the juno-cookbook checkout
java -jar spring-proxy/target/spring-proxy-0.1.2.jar --juno.upstream.url=http://localhost:8081
curl http://localhost:8080/v1/models
```

## Tests

`mvn test -pl spring-proxy` needs no model: an in-process HTTP server stands in for Juno. The tests
check `/ping`, forwarding of the model list and of a dotted model ID, request body and header
propagation on a blocking chat completion, SSE pass-through, and both native inference endpoints.
`spring-proxy/test-endpoints.sh` is a `curl` smoke test of every endpoint against a running proxy
and Juno; it takes the first model from `/v1/models` unless `MODEL` is set, and exits 0 only when
every endpoint answers as expected.
