(ch-7-3)=
# 7.3. Performance Report

This documentation does not quote throughput figures. A figure is only meaningful together with
the host, the model, the settings and the clocks it was taken under, and those belong next to the
run itself, not in prose that outlives it.

## Where the measurements are

- **Benchmark runs.** Every published run, with its host description, settings, per-repetition
  results, GPU clock samples and JFR extracts, is a directory under `docs/perf-compare/` in the
  public [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository. Each directory has
  an `INDEX.md` that states what was measured and how.
- **AWS matrix.** The 0.1.x baseline on AWS hardware is the interactive table
  [juno_test_matrix.html](https://ml.cab/juno_test_matrix.html).
- **Your hardware.** The hardware validation kit ([Chapter 8.3](#ch-8-3)) takes the same readings
  on your machine.

Every run follows the rules in [Performance methodology](#ch-7-2). Read a figure with its run's
`host.json` and in-window GPU clock beside it, and compare figures only within one host.

## What to expect from the settings

These are directions, not numbers, and each is measured in the runs above:

- **GPU defaults.** On CUDA, the `auto` defaults (layer residency, packed weights, GPU attention,
  the decode region) are the fast configuration; turning one off is for comparison or
  troubleshooting. See [GPU tuning](#ch-13-6).
- **Concurrent clients.** `--parallel 8` raises aggregate throughput over `--parallel 1` in local
  mode, on the CPU and on the GPU, at lower mean latency. In a cluster it does not; keep `1`.
- **Quantized KV.** `q8_0` keys and values hold more sessions in the same memory with little
  quality cost; see [KV cache](#ch-13-2).
- **Speculative decoding.** `ngram-simple` helps on repetitive output and falls back to plain decoding on free-form text;
  `draft-simple` is currently slower than plain decoding. See [Chapter 13.8](#ch-13-8).
- **CPU kernels.** The integer kernels are the fast CPU path and give the same results at any
  `--threads` count; the float kernels are a fallback. See [CPU tuning](#ch-13-7).

## See also

- [Chapter 7.2 -- Performance Methodology](#ch-7-2)
- [Chapter 7.1 -- JFR and Metrics](#ch-7-1)
- [Chapter 13.6 -- GPU Tuning](#ch-13-6)

---

[<- 7.2 Performance Methodology](#ch-7-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [8.1 Build and Test ->](#ch-8-1)
