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

## Feature checks on real models

End-to-end checks that drive a real server over REST and compare replies, memory and refusals
across settings are probes of the hardware validation kit ([Chapter 8.3](#ch-8-3)), in the public
[`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository. A probe whose id starts with
`gpu.` is the same check on the GPU.

| Probe | What it checks |
|---|---|
| `consistency.tinyllama` | Static batching and sessions give the replies of single requests; unsupported architectures are refused |
| `long-prompt.*` | Prompts of 128, 512 and 2048 tokens on both schedules: streamed text equal to blocking text |
| `session.save-restore.*` | A session saved after its first turn and restored in a new JVM gives the uninterrupted second turn |
| `schedule.tinyllama` | Static against continuous: blocking, streamed and prefix-reuse replies, and idle KV pages reclaimed with replies unchanged |
| `gpu.residency.tinyllama` | The device-resident decode region against `--gpu-residency off`: greedy output, notices, device memory |
| `gpu.weight-budget.*` | The device memory announced before a weight upload against the memory held, and the notice for a format expanded to FP16 |
| `grammar.tinyllama`, `tools.qwen2.5-3b` | Constrained decoding and tool calling, and their refusals |
| `reasoning.r1-distill-qwen-7b` | A model that reasons first (DeepSeek-R1-Distill-Qwen-7B): `reasoning_content` apart from `content`, blocking and streamed; JSON mode after the reasoning; tools refused |
| `context-policy.*` | Context shift opt-in, the decode-time shift and the limit error |
| `cpu.hot-path.*`, `gpu.packed-kquant.*` | The CPU integer kernels and the packed GPU matmul (K-quant, Q4_0 and IQ4_NL files) |

One probe runs alone with `./juno-kit.sh --probes <id> --yes`; `--plan` first shows what would run.
The regression gates that compare two builds are scripts in the same repository, under
`scripts/gate/` ([Chapter 7.2](#ch-7-2)).

## See also

- [Chapter 8.2 -- GPU Tests](#ch-8-2)
- [Chapter 8.3 -- Hardware Validation Kit](#ch-8-3)
- [Chapter 3.7 -- Test Mode](#ch-3-7)
- [Chapter 4.8 -- Testing Checklist](#ch-4-8)

---

[<- 7.3 Performance Report](#ch-7-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [8.2 GPU Tests ->](#ch-8-2)
