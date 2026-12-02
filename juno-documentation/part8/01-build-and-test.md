(ch-8-1)=
# 8.1. Build and Test

Requires JDK 25+ and Maven 3.8+.

```bash
mvn clean package -DskipTests          # build: juno-player emits thin jar + *-shaded.jar runnable

mvn test -pl tokenizer,lora,node,coordinator,sampler,kvcache,health,registry,vision,metrics,juno-player
                                       # unit tests: no model file, no GPU needed

mvn verify -pl juno-master             # integration tests: forks 3 JVM nodes (stub mode)
                                       # includes ThreeNodeClusterIT and TensorParallelClusterIT

mvn verify -pl juno-master -Pintegration -DMODELS=/abs/a.gguf,/abs/b.gguf
                                       # ModelLiveRunnerIT: the 12 live checks of ./juno test on
                                       # each listed model (comma-separated absolute paths); on
                                       # the GPU when one is present

./juno test --model-path /path/to/model.gguf   # the same 12 checks from the launcher, exits 0/1
```

**Windows (Command Prompt):**
```bat
mvn clean package -DskipTests

mvn test -pl tokenizer,lora,node,coordinator,sampler,kvcache,health,registry,vision,metrics,juno-player

mvn verify -pl juno-master

mvn verify -pl juno-master -Pintegration -DMODELS=C:\models\a.gguf,C:\models\b.gguf

juno.bat test --model-path models\model.gguf
```

The `node` module's tests run with `--add-modules jdk.incubator.vector`, which the CPU integer
kernels need; the build configures this. A test run without it exercises the float kernels.

## Smoke tests on real models

End-to-end smoke scripts drive a real server over REST and compare replies, memory and refusals
across settings. They live in the public [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit)
repository under `scripts/performance-tests/`:

| Script | What it checks |
|---|---|
| `smoke-consistency.sh` | Replies across surfaces and settings agree |
| `smoke-long-prompt-prefill.sh` | Long prompts (128, 512, 2048 tokens) on both schedules: HTTP 200, prompt length, streamed text equals unstreamed text; optionally identical greedy answers against an earlier build (`--baseline-jar`) |
| `smoke-kv-cache.sh` | Shared prompts, idle page reclaim, and a session saved, the server killed, and the session restored on the other schedule (`--gpu` for CUDA) |
| `smoke-gpu-residency.sh` | The device-resident decode region against `--gpu-residency off`: greedy output, notices, and device memory per request; then cluster mode, pipeline and tensor (CUDA) |

The same folder holds smoke scripts for the other feature areas (`smoke-grammar.sh`,
`smoke-tools.sh`, `smoke-context-policy.sh`, `smoke-cpu-kernels.sh`, `smoke-cpu-hot-path.sh`,
`smoke-packed-kquant-matmul.sh`); each prints its usage with `--help`.

## See also

- [Chapter 8.2 -- GPU Tests](#ch-8-2)
- [Chapter 8.3 -- Hardware Validation Kit](#ch-8-3)
- [Chapter 3.7 -- Test Mode](#ch-3-7)
- [Chapter 4.8 -- Testing Checklist](#ch-4-8)

---

[<- 7.3 Performance Report](#ch-7-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [8.2 GPU Tests ->](#ch-8-2)
