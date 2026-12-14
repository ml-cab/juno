(ch-7-2)=
# 7.2. Performance Methodology

This chapter covers how Juno's performance is measured: the rules a reading must follow to be
comparable, how to reproduce a run, and how to extract numbers from JFR. The scripts it names live
in the public [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository: the regression
gates under `scripts/gate/`, the microbenchmarks and the prefill breakdown under `scripts/bench/`, the
AWS automation under `scripts/aws/`, and the published runs under `perf-compare/`. Each script prints
its usage with `--help`.

---

## Rules for a comparable reading

A throughput figure is only worth comparing when both sides were taken the same way. Every
benchmark harness in `juno-test-kit` applies these rules, and a figure taken by hand should too.

- **Same instrumentation.** Every run records under the one shared JFR settings file
  ([Chapter 7.1](#ch-7-1)). A recording whose settings could not be loaded says so and is not
  compared with one taken under the Juno settings.
- **Prefill and generation measured apart.** Prompt processing and token generation are separate
  lanes with their own requests: a prefill reading uses a long prompt and few generated tokens, a
  generation reading a short prompt and a fixed number of tokens (`min_tokens` holds the model to
  it). Mixing them in one request makes neither figure meaningful.
- **Same prompt, counted the same way.** Both sides of a comparison process the same number of
  prompt tokens; the harness checks the server's own `usage.prompt_tokens`.
- **Warm, repeated, fixed heap.** The engine is warmed up before the measured window; each
  reading is several repetitions with a fixed heap, reported as median, minimum and maximum.
- **Noisy readings are not scored.** A reading whose repetitions spread by more than 15% of the
  median, or one taken while another process used the CPU or the GPU, is re-run; if it stays
  noisy, it is marked `NOISY` and not scored. A reading with no valid repetition is `NOISY` too.
- **GPU clocks are recorded.** A consumer GPU can heat into thermal slowdown during a long prefill,
  and pinning clocks is not possible on every card. The harness samples the GPU clock, power and
  slowdown reasons while each measured request runs and stores them beside the result; read a
  long-window figure with its in-window clock beside it.
- **The right clock for spans.** On a host whose kernel rejected the CPU timestamp counter, JFR
  spans are recorded on the operating-system clock ([Chapter 7.1](#ch-7-1)).
- **Threads match.** CPU readings state `--threads`, and both sides of a comparison use the same
  count.
- **Two builds, one session.** A comparison of two Juno builds alternates them in the same hour,
  with CPU and GPU clocks pinned on every invocation, and scores the medians of three rounds per
  build. `scripts/gate/run-gate.sh` runs it and lists its bars with `--help`.
- **A machine is compared only with itself.** A reading from one host is never compared with
  another host's throughput; the hardware validation kit ([Chapter 8.3](#ch-8-3)) reports readings
  within one run only.
- **Every published figure cites its run.** A figure quoted in a document names the run directory
  it came from.

---

## Reproducing a run

### 1. Build

```bash
mvn clean package -DskipTests
```

### 2. Run with JFR enabled

```bash
# CPU single-node
./juno local --cpu \
  --model-path models/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf \
  --max-tokens 50 \
  --jfr 5m

# 3-node CPU cluster
./juno --cpu \
  --model-path models/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf \
  --pType pipeline --nodes 3 \
  --max-tokens 50 \
  --jfr 5m

# GPU single-node (CUDA defaults: auto layers, packed weights, GPU attention, decode region)
./juno local \
  --model-path models/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf \
  --max-tokens 200 \
  --jfr 5m
```

JFR files are written as `juno-<modelStem>-<timestamp>.jfr` (local/coordinator) or
`juno-<nodeId>-<modelStem>-<timestamp>.jfr` (cluster nodes) in the project root. Cluster runs
produce one file per JVM. LoRA training uses the same `--jfr` path:

```bash
./juno lora --model-path models/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf --jfr 1m
```

### 3. Extract metrics

```bash
mvn package -pl metrics -am -DskipTests
java -cp metrics/target/metrics-*.jar cab.ml.juno.metrics.MetricsMain   # every mapped .jfr in the project root
cat target/metrics/metrics.json
```

`MetricsMain` maps each `juno-<modelStem>-*.jfr` in the project root to an entry in
`metrics/src/main/resources/models.json` and writes one snapshot per matched file. For one
recording you took yourself, use `JfrMetricsCli` ([Chapter 7.1](#ch-7-1)). For TPS, read the
coordinator recording. For cross-JVM percentiles, call
`MetricsMain.extractToJsonMerged(List<Path>, modelStem, modelFilename)` from Java.

Key fields to record:

| JFR event | Field | What it measures |
|-----------|-------|---------------|
| `juno.TokenProduced` | `tps` | Delivered tokens per second |
| `juno.ForwardPass` | prefill and decode p95 | Per-node forward time |
| `juno.MatVec` | `prefill.total_ms`, `decode.total_ms` | Matmul time by phase |
| `juno.WindowStep` | per step | Where a prefill window's time goes |
| `jdk.GCPhasePause` | `max_ms` | Whether a collection pause distorted the window |

### Prefill breakdown

A prefill window is covered by spans end to end on the LLaMA-family, Phi-3 and Qwen3 handlers:
the per-operation events, `juno.WindowStep` for the rest, and, with the device totals on, the GPU
kernels and copies inside them ([Chapter 7.1](#ch-7-1)). `scripts/bench/prefill-breakdown.sh RUN_DIR`
turns the prefill repetitions of a harness run taken with device spans into a per-term table that
does not double count: nested terms are subtracted from their parent, and what no span covers is
reported as `residue`. The script fails when the residue is above 5% (`--max-residue-pct`), since
a breakdown with a large uncovered share does not say where the time went.

---

## Concurrent session tests

Aggregate throughput across concurrent sessions needs the REST API:

```bash
./juno local \
  --model-path models/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf \
  --api-port 8080 --parallel 8 \
  --jfr 5m &

# in a separate shell, send 9 concurrent requests
for i in $(seq 1 9); do
  curl -s -X POST http://localhost:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"tinyllama","messages":[{"role":"user","content":"count to 50"}],"max_tokens":50}' &
done
wait
```

Compare `--parallel 1` and `--parallel 8` on the same host; see
[Schedules and batching](#ch-13-1) for what each schedule does with concurrent requests.

---

## AWS performance matrix

The interactive results table [juno_test_matrix.html](https://ml.cab/juno_test_matrix.html) holds
the 0.1.x baseline runs on AWS (CPU `m7i-flex.large`, GPU `g4dn.2xlarge` with an NVIDIA T4,
TinyLlama Q4_K_M). Its runner, `scripts/aws/performance-test.sh`, reads the cells to run
from `scripts/aws/matrix.tsv`, deploys a cluster with `juno-deploy.sh` for each cell, sends
the workload from `scripts/aws/scenarios.yaml`, gathers the coordinator's `juno.TokenProduced.tps`
into the matrix and regenerates the HTML.

| Column | Meaning |
|--------|---------|
| `hw` | `cpu` or `gpu` |
| `pt` | Parallelism type: `pipeline` or `tensor` |
| `n` | Number of transformer nodes |
| `co` | Coordinator placement: `embedded` or `separate` |
| `dt` | Activation wire dtype: `FP16`, `FP32` or `INT8` |
| `bo` | Byte order: `BE` or `LE` |
| `lo` | LoRA adapter overlay: `off` or adapter rank |
| `l1` / `l9` | Long-form, 1 session / 9 concurrent sessions |
| `c1` / `c9` | Conversational (growing context), 1 session / 9 concurrent sessions |

Cell status in `matrix.tsv` is `D:<tps>` (done), `P` (pending), `A` (added) or `NA`.

| Command | Description |
|---------|-------------|
| `performance-test.sh` | Run the selection in a background screen session |
| `performance-test.sh --foreground` | Same, logging to the terminal |
| `performance-test.sh --list` | Print the selected cells and exit |
| `performance-test.sh --pending` / `--all` | Unfinished cells (the default) / every applicable cell |
| `performance-test.sh --row ID --col l1` | One cell; `--from ID --to ID` for a range |
| `performance-test.sh --git REF` | Branch, tag or commit deployed on EC2 |
| `performance-test.sh --parse` | Rebuild the matrix from a captured scenario log |

---

## LoRA training on the GPU

The GPU training path (resident frozen weights, microbatched GEMM, adapters and optimizer on the
host) is gated against the CPU path in one test:

```bash
mvn test -Dgroups=gpu -pl node -Dtest=LoraTrainableHandlerGpuBackwardTest
```

`#cpu_gpu_grad_parity_qv` checks that loss and A/B gradients agree between CPU and GPU;
`#speed_gates_qv` requires the GPU backward pass at least 2x and the end-to-end step at least 1.5x
faster than the CPU's, on TinyLlama Q4_K_M, targets `qv`, rank 8, sequence 64, microbatch 8, with
one warm-up and three measured updates. The adjoint `dot(W*x, g) == dot(x, W^T*g)` is checked by
`CudaMatVecTransposeTest` / `RocmMatVecTransposeTest`, microbatch GEMM parity by
`GpuBlasOpsTest`. JFR labels the resident transpose as `cuda-resident-transpose` /
`cuda-resident-fp16-transpose` (FP16 when microbatch is 1) and the `rocm-` equivalents.

DoRA's exact norm refresh is correctness-complete but has no performance gate; prefer LoRA or
rsLoRA for large all-linear jobs.

---

## Submitting results

The simplest way to send results from your hardware is the hardware validation kit
([Chapter 8.3](#ch-8-3)), which takes the readings by these rules and packs them into one zip. For
a single run, send the JFR Metrics Summary to [dev@ml.cab](mailto:dev@ml.cab) with the GPU or CPU
details, the startup command, and the `juno.TokenProduced.tps` and `juno.ForwardPass` p95 values.

---

[<- 7.1 JFR and Metrics](#ch-7-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [7.3 Performance Report ->](#ch-7-3)
