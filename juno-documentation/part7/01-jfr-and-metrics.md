(ch-7-1)=
# 7.1. JFR and Metrics

Every launcher mode accepts `--jfr DURATION` to record Java Flight Recorder data with custom
event types (`juno.MatVec`, `juno.ForwardPass`, `juno.TokenProduced`, tokenizer events,
`juno.LoraTrainStep`, and more). Coordinator and forked nodes each emit separate `.jfr` files in
cluster runs. See [Key design decisions](#ch-2-5) for how
this is wired internally.

### Metrics

```bash
# Automatic in local mode (single JVM: all juno.* events in one .jfr file)
./juno local --model-path /path/to/model.gguf --jfr 5m

# Cluster mode: coordinator + each node write separate .jfr files. On exit the launcher
# calls MetricsMain.extractToJson() once per existing file and prints each summary;
# target/metrics/metrics.json reflects the last processed file. For throughput (TPS),
# use the coordinator recording (juno.TokenProduced lives on the coordinator JVM).

# Manual extraction from .jfr files in the project root
mvn package -pl metrics -am -DskipTests
java -cp metrics/target/metrics-*.jar cab.ml.juno.metrics.MetricsMain
# Output: target/metrics/metrics.json (one snapshot per mapped .jfr in project root)
```

The JSON report includes the following `juno.TokenProduced` fields derived from the coordinator
JFR file. These are the primary throughput metrics for performance comparison:

| Field | Description |
|-------|-------------|
| `juno.TokenProduced.count` | Total tokens delivered to clients in the recording window |
| `juno.TokenProduced.elapsed_seconds` | Wall-clock span from first to last delivered token |
| `juno.TokenProduced.tps` | Aggregate tokens per second (`count / elapsed_seconds`) |

It also reports the JVM-side figures a throughput number has to be read against. A short
measurement window holding one long collection pause reports a drop that looks exactly like a
code regression; these tell the two apart:

| Field | Description |
|-------|-------------|
| `jdk.GCPhasePause.count` / `.max_ms` / `.total_ms` | Collection pauses in the window. Re-run rather than score a result whose `max_ms` is a large fraction of its window |
| `jdk.ThreadAllocationStatistics.bytes_total` | Bytes allocated across all threads since each thread started (includes model load in a long-lived server) |
| `jdk.ThreadAllocationStatistics.bytes_in_recording` | Bytes allocated while the recording ran; the figure to compare when a recording covers one request |
| `jdk.ObjectAllocationSample.count` / `.weight_total_bytes`, `.top_sites.<method>.bytes` | Sampled allocation volume, and where it was allocated (ten sites at most) |
| `jdk.ExecutionSample.count`, `.top_methods.<method>.samples` | Where CPU time went (ten methods at most) |
| `jdk.NativeMethodSample.count`, `.top_methods.<method>.samples` | Threads inside a native call (GPU driver calls, socket polls), which execution samples do not see. Idle waits count too, so compare runs by method name |
| `jdk.JavaMonitorEnter.total_ms` / `jdk.ThreadPark.total_ms` | Time lost to monitor contention and to parking |

### A recording you took yourself

```bash
java -cp metrics/target/metrics-*.jar cab.ml.juno.metrics.JfrMetricsCli \
  /path/to/recording.jfr /path/to/metrics.json [model-stem] [model-filename]
```

`JfrMetricsCli` extracts one named recording to one named file, without the project-root scan and
without the model being listed in `models.json`. Use it when you control the recording window, for
example a `jcmd <pid> JFR.start` taken after warming the engine up so that only the request you
mean to measure is inside it. It fails on a missing or empty recording instead of writing a report
of zeroes.

## One JFR configuration for every recording

Two throughput measurements are comparable only when both were recorded under the same
instrumentation overhead. Every recording Juno takes therefore uses one settings file,
`juno-metrics.jfc`, packaged in the `metrics` module (`metrics/src/main/resources/`) and so in the runnable jar: the `test` command, each forked cluster node, and
the local, LoRA and cluster-coordinator recordings. It enables every `juno.*` event except the
device-copy totals below, plus the JVM events tabulated above.

Point a run at a different file with `JUNO_JFR_SETTINGS=/path/to/custom.jfc` (launchers) or
`-Djuno.jfr.settings=/path/to/custom.jfc` (a bare `java -jar`). If the file cannot be found the
run falls back to the JDK's default settings and says so.

## Inference event catalog

| Event | Emitted when / what it covers |
|-------|------------------|
| `juno.TokenProduced` | Each token delivered to a client (coordinator) |
| `juno.ForwardPass` | Each forward call of a handler, prefill and decode |
| `juno.MatVec` | Each matmul call; `windowSize` is the batch width (1 for a single matrix-vector product), so its time splits into prefill and decode |
| `juno.RmsNorm`, `juno.Rope`, `juno.Attention`, `juno.ResidualAdd`, `juno.SwiGlu` | The operations between matmuls |
| `juno.WindowStep` | The rest of a prefill window, one event per step per layer: `embed`, `projection`, `bias_add`, `kv_write`, `lm_head`, `device_layer` (one call into the device-resident prefill region) |
| `juno.ContextShift` | Each context shift: positions before, tokens kept and dropped, duration |
| `juno.PromptEncode` | Encoding a request's formatted prompt into token ids |
| `juno.PrefillBatch` | Each prefill window: its width and start position |
| `juno.ContinuousStep` | Each shared engine step under `--schedule continuous`: running-set size and decode batch |
| `juno.GrammarConstrained` | A request attached a grammar (JSON modes, tools, GBNF) |
| `juno.Speculation` | Each speculative draft/verify round: tokens proposed and accepted |
| `juno.DeviceStaging` | Host-device, device-host and device-device copies, totals per site and phase (off by default) |
| `juno.WeightDequant` | Weight dequantizations, totals (off by default) |
| `juno.DeviceCompute` | Device kernel launches and their time, totals per kernel site (off by default) |

The JSON keys follow the event names: `juno.WindowStep.<step>.{count,prefill.total_ms,decode.total_ms}`,
`juno.MatVec.{prefill,decode}.{count,total_ms}`, and for the device totals
`juno.DeviceStaging.{H2D,D2H,D2D}[.<phase>].{count,bytes,estimated_total_ms}`,
`juno.DeviceStaging.site.<site>.<phase>.*`, `juno.WeightDequant.{count,total_ms}` (also per
`.device`, `.host` and `.format.<F>`), and `juno.DeviceCompute.site.<site>.<phase>.*`.

### Device copy and kernel totals

`juno.MatVec` times a GPU matmul as one span, which hides the copies, dequantization and kernel
inside it. The three device events break those terms out. They are totals committed per site and
phase when the recording ends, not one event per copy, and they are off in `juno-metrics.jfc` because
counting every copy costs a measurable share of a prefill window. Turn them on for a breakdown run
by layering `juno-metrics-spans.jfc` (next to it in `metrics/src/main/resources/`) over the base
file on a running engine:

```bash
jcmd <pid> JFR.start name=spans filename=spans.jfr \
  settings=metrics/src/main/resources/juno-metrics.jfc \
  settings=metrics/src/main/resources/juno-metrics-spans.jfc
```

Asynchronous copies and kernels are timed on the device between two stream events; decode copies
and launches are counted, not timed. With the events off, every copy and kernel site is the plain
call.

## JFR durations on a host that rejected the CPU timestamp counter

The JVM stamps events with the CPU's timestamp counter whenever the processor advertises an
invariant one, even when the kernel has found the counters out of step across cores and switched
its own clock away from them. On such a host a span that starts on one core and ends on another is
misread by the difference between their counters, while latencies Juno reports from its own clock
stay right. Check with:

```bash
cat /sys/devices/system/clocksource/clocksource0/current_clocksource   # anything but "tsc"
journalctl -k -b 0 | grep -i "tsc"                                       # "Marking TSC unstable"
```

If the clocksource is not `tsc`, make the recorder read the operating-system clock for that run:

```bash
JUNO_JVM_OPTS="-XX:+UnlockExperimentalVMOptions -XX:-UseFastUnorderedTimeStamps" \
  ./juno local --model-path /path/to/model.gguf --jfr 5m
```

Each event then costs a few microseconds more. The benchmark harnesses apply this automatically and
record which clock a run used.

AWS cluster JFR:

```bash
./launcher.sh juno-deploy.sh setup --jfr 2m ...
# Ctrl+C -> recordings collected from all nodes -> metrics printed -> instances stopped
```

## LoRA training event catalog

LoRA training uses the same programmatic JFR recording as `./juno local --jfr`, not the JVM
`-XX:StartFlightRecording` flag. On exit, metrics are auto-extracted to
`target/metrics/metrics.json` and a console summary is printed.

```bash
./juno lora --model-path /path/to/model.gguf --jfr 1m --lora-mode dora
# train, then quit: prints JFR Metrics Summary and writes target/metrics/metrics.json
```

**Event catalog:**

| Event | Emitted when |
|-------|-------------|
| `juno.LoraTrainStep` | Once per optimizer update |
| `juno.LoraValidation` | Once per validation pass (requires `--lora-validation-split > 0`) |
| `juno.LoraNormRefresh` | Once per DoRA norm-cache refresh (DoRA only) |
| `juno.LoraMerge` | Once per `juno merge` completion |
| `juno.LoraPlayback` | Once per `--lora-play` adapter load |
| `juno.LoraCheckpoint` | Once per `/save` or checkpoint load |
| `juno.ForwardPass` | Per transformer layer forward pass |
| `juno.MatVec` | Per matVec call (shared with inference path) |

Every LoRA event carries `LoraMetricsIdentity` fields: `algorithm` (lora / rslora / dora /
qa-lora), `scaling`, `initialization`, `architecture`, `trainDevice` (cpu / cuda / rocm),
`rank`, `alpha`, `targets`, `groupWidth` (QA-LoRA only).

**Key JSON keys** (extracted to `target/metrics/metrics.json`):

```
juno.LoraTrainStep.count
juno.LoraTrainStep.forward_ms.p95
juno.LoraTrainStep.backward_ms.p95
juno.LoraTrainStep.optimizer_ms.p95
juno.LoraTrainStep.total_ms.p95
juno.LoraTrainStep.frozen_forward_ms.p95       # non-zero only on GPU path
juno.LoraTrainStep.frozen_transpose_ms.p95     # non-zero only on GPU path
juno.LoraTrainStep.adapter_backward_ms.p95
juno.LoraTrainStep.loss.last
juno.LoraTrainStep.loss.mean
juno.LoraTrainStep.grad_norm.p95
juno.LoraTrainStep.clipped.fraction
juno.LoraTrainStep.by_algorithm.<algo>.total_ms.p95

juno.LoraValidation.count
juno.LoraValidation.loss.best
juno.LoraValidation.duration_ms.p95

juno.LoraMerge.count
juno.LoraMerge.duration_ms.p95
juno.LoraMerge.rmse.last                       # non-zero for source-type-projected merges
juno.LoraMerge.delta_retention.last            # non-zero for source-type-projected merges

juno.LoraNormRefresh.count
juno.LoraNormRefresh.duration_ms.p95

juno.LoraPlayback.count
juno.LoraPlayback.load_ms.p95

juno.LoraCheckpoint.count
```

Rules:
- Missing series return 0, never NaN.
- Frozen forward/transpose timing fields are zero on CPU-only runs.
- Projected-merge RMSE and delta-retention are approximate requantization quality, not exact
  QA-LoRA closure proofs.
- Older `.jfr` files without new fields still extract cleanly via guarded field reads.

## See also

- [Chapter 2.5 -- Key Design Decisions](#ch-2-5)
- [Chapter 4.3 -- Training Guide](#ch-4-3)
- [Chapter 7.2 -- Performance Methodology](#ch-7-2)

---

[<- 6.3 Windows Notes](#ch-6-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [7.2 Performance Methodology ->](#ch-7-2)
