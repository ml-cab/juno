(ch-3-2)=
# 3.2. Flags

Every flag below is also listed by `./juno --help`. Most have an environment variable of the same
meaning (column **Env**); an explicit flag wins over the variable. The **Commands** column uses
`cluster`, `local` and `lora` for the three running modes. Rows that need more than a line link to
the chapter that explains them.

## Model and runtime

| Flag | Default | Commands | Env | Description |
|------|---------|----------|-----|-------------|
| `--model-path PATH` | (none) | all | `MODEL_PATH` | GGUF or llamafile to load. Required unless `--hf` is given |
| `--hf REPO[:QUANT]` | (none) | cluster, local, lora | `JUNO_HF` | Resolve a Hugging Face Hub repository to a cached local GGUF and use it as the model. `QUANT` defaults to `Q4_K_M` when present. With `--model-path`, both must name the same file. See [Chapter 3.9](#ch-3-9) |
| `--mmproj-path PATH` | (none) | local | `MMPROJ_PATH` | Separate mmproj GGUF holding the vision encoder. See [Chapter 12.2](#ch-12-2) |
| `--heap SIZE` | derived | all | `HEAP` | JVM heap per JVM, for example `8g`. Unset: model file size x1.5 + 2 GiB, clamped to 4g..48g (4g with `--hf`). See [Chapter 1.4](#ch-1-4) |
| `--nodes N` | `3` | local | `NODES` | Number of in-process shards |
| `--pType pipeline\|tensor` | `pipeline` | cluster, test | `PTYPE` | Parallelism type. See [Chapter 2.2](#ch-2-2) |
| `--dtype FLOAT32\|FLOAT16\|INT8` | `FLOAT16` | cluster, local | `DTYPE` | Activation wire format between nodes. The launchers also accept the shorthands `--float32`, `--float16` (or `--fp16`) and `--int8` |
| `--byteOrder BE\|LE` | `BE` | cluster | `BYTE_ORDER` | Activation byte order; must match across all JVMs (propagated by the launchers) |
| `--threads N` | all processors | cluster, local, lora | `JUNO_THREADS` | CPU matmul threads per JVM; cluster nodes default to an even share of the cores. A value that is not a positive integer is refused. See [Chapter 13.7](#ch-13-7) |
| `--mmap-weights auto\|on\|off` | `auto` | cluster, local, lora | `JUNO_MMAP_WEIGHTS` | How the packed weights are held. `on` maps the model file and the CPU reads the weights in place from the operating system's file cache: loading takes seconds, the Java heap holds no weights, and processes on one file share its memory; the first request reads the file from disk if it is not cached yet. `off` reads every tensor into memory at startup, which counts against the JVM's direct-memory limit. `auto` is `on`. A value other than these three is refused |
| `--ggufRopeFix true\|false` | `true` | cluster, local, lora | `JUNO_GGUF_ROPE_FIX` | Correct at load, in memory, the rotary metadata of known defective model files; the file is never changed. One file is known: the public gte-multilingual-reranker-base GGUF, which declares linear RoPE scaling without its factor. `true` uses the model's published base and factor and says so on the startup line; `false` refuses the file. Also `--ggufRopeFix=true`. See [Chapter 5.6](#ch-5-6) |
| `--encoderGelu tanh\|exact` | `tanh` | cluster, local, lora | `JUNO_ENCODER_GELU` | The GELU of the BERT encoders (the `bert` embedding models and rerankers; other encoders and every chat model keep their own activation). `tanh` is the approximation `x/2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`; `exact` is `x/2 (1 + erf(x / sqrt 2))`, the activation those models were trained with. Scores and vectors move slightly between the two (on bge-reranker-base up to 0.4% of the score range); document order does not change on the test pairs. The startup line names `exact` when it applies. Also `--encoderGelu=exact`. See [Chapter 5.6](#ch-5-6) |
| `--cpu` | (off) | cluster, local | `JUNO_USE_GPU=false` | Force CPU inference. Does not enable LoRA mode |
| `--verbose` / `-v` | (off) | cluster, local, lora | | Full logging; the LoRA default is a progress bar |
| `--jfr DURATION` | (none) | cluster, local, lora | | Java Flight Recording, for example `30s`, `5m`. See [Chapter 7.1](#ch-7-1) |

## Sampling and output

| Flag | Default | Commands | Env | Description |
|------|---------|----------|-----|-------------|
| `--max-tokens N` | `200` | cluster, local, lora | `MAX_TOKENS` | Maximum tokens per response |
| `--temperature F` | `0.7` | all | `TEMPERATURE` | Sampling temperature; `0` selects greedy decoding |
| `--top-k N` | `50` | all | `TOP_K` | Top-K cutoff (`0` = disabled) |
| `--top-p F` | `0.9` | all | `TOP_P` | Nucleus cutoff (`0` = disabled) |
| `--grammar-file PATH` | (none) | cluster, local | `JUNO_GRAMMAR_FILE` | GBNF grammar constraining every reply (REPL and API) unless a request sets its own. Exclusive with `--json-schema-file`. See [Chapter 13.5](#ch-13-5) |
| `--json-schema-file PATH` | (none) | cluster, local | `JUNO_JSON_SCHEMA_FILE` | JSON Schema (supported subset) compiled to a grammar; unsupported keywords stop startup. See [Chapter 13.5](#ch-13-5) |
| `--spec-type none\|ngram-simple\|draft-simple` | `none` | local | `JUNO_SPEC_TYPE` | Speculative decoding. Output is identical to `none`. See [Chapter 13.8](#ch-13-8) |
| `--spec-ngram-n N` | `3` | local | `JUNO_SPEC_NGRAM_N` | Ngram order of the draft cache (`ngram-simple`) |
| `--spec-ngram-m N` | `4` | local | `JUNO_SPEC_NGRAM_M` | Tokens drafted per verify round |
| `--model-draft PATH` | (none) | local | `JUNO_MODEL_DRAFT` | Draft model for `draft-simple`; must share the target's vocabulary |

## GPU

| Flag | Default | Commands | Env | Description |
|------|---------|----------|-----|-------------|
| `--gpu-layers N\|all\|auto` | `auto` | cluster, local | `JUNO_GPU_LAYERS` | Transformer layers resident on the GPU. `auto` uploads as many as fit while keeping memory free for the forward pass; `all` forces every layer (may run out of memory); `0` keeps every layer on the CPU |
| `--mmq on\|off\|auto` | `auto` | cluster, local | `JUNO_MMQ` | Keep Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the device (CUDA; Q8_0, Q4_0 and IQ4_NL when a row is a multiple of 256 weights). `off` expands them to FP16, 2 bytes per weight: a debugging baseline. Other formats are always expanded, and startup says so. See [Chapter 2.4](#ch-2-4) |
| `--gpu-attention on\|off\|auto` | `auto` | cluster, local | `JUNO_GPU_ATTENTION` | Attention on the GPU over a device copy of the KV (CUDA). `off` is the CPU-parity baseline |
| `--gpu-residency on\|off\|auto` | `auto` | cluster, local | `JUNO_GPU_RESIDENCY` | Run whole decode layers on the device (CUDA, packed weights). `off` keeps the op-at-a-time path |
| `--prefill single\|batched` | `batched` | cluster, local, lora | | `batched` runs windowed prefill; `single` is the per-token loop, kept for comparison |
| `--prefill-batch N` | sized to the prompt on a GPU with `static`; `32` otherwise | cluster, local | `JUNO_PREFILL_BATCH` | Maximum prompt tokens per prefill window. See [Chapter 13.1](#ch-13-1) |

All four GPU switches are explained, with what each one does on each model family, in
[GPU tuning](#ch-13-6).

## Serving, batching and KV cache

| Flag | Default | Commands | Env | Description |
|------|---------|----------|-----|-------------|
| `--api-port N` | (none) | cluster, local, lora | `API_PORT` | Start the REST API on port N alongside the REPL. See [Part 5](#ch-5-1) |
| `--embeddings` | (off) | cluster, local | | Enable `POST /v1/embeddings` for a chat model; an embedding model (`bert`, `nomic-bert`) has it on without the flag. See [Chapter 5.5](#ch-5-5) |
| `--pooling mean\|cls\|last` | `mean` | cluster, local | | Default pooling for `/v1/embeddings` on a chat model; an embedding model uses the pooling its file declares (the flag prints a notice; `x_juno_pooling` overrides per request) |
| `--schedule static\|continuous` | `static` | cluster, local | `JUNO_SCHEDULE` | Serving schedule; cluster launches fall back to `static`. See [Chapter 13.1](#ch-13-1) |
| `--parallel N` | `1` | cluster, local | `JUNO_PARALLEL` | Static micro-batch size; under `continuous`, the running-set cap (8 when N is 1) |
| `--batch-window-ms M` | `50` when N > 1 | cluster, local | `JUNO_BATCH_WINDOW_MS` | How long a static batch waits for company after its first request |
| `--max-bias-entries N` | `300` | cluster, local | `JUNO_MAX_BIAS_ENTRIES` | Most `logit_bias` entries per request; more is HTTP 400. `0` turns `logit_bias` off (any entry is HTTP 400). See [Chapter 5.2](#ch-5-2) |
| `--max-choices N` | `16` | cluster, local | `JUNO_MAX_CHOICES` | Highest `n` per chat completion; above it is HTTP 400. `1` turns `n` above 1 off. Must be at least 1 |
| `--choices-stream MODE` | `interleaved` | cluster, local | `JUNO_CHOICES_STREAM` | Streaming order when a request asks for several choices: `interleaved` (chunks as produced, each with its choice index) or `sequential` (choice 0 to its end, then choice 1, ...) |
| `--cache-type-k f16\|f32\|q8_0\|q4_0` | `f16` | cluster, local, lora | `JUNO_CACHE_TYPE_K` | Element type of the K cache. See [Chapter 13.2](#ch-13-2) |
| `--cache-type-v f16\|f32\|q8_0\|q4_0` | `f16` | cluster, local, lora | `JUNO_CACHE_TYPE_V` | Element type of the V cache |
| `--kv-page-size N` | `16` | cluster, local | `JUNO_KV_PAGE_SIZE` | Tokens per KV page under `continuous`; ignored under `static` |
| `--prefix-cache-tokens N` | a quarter of the heap, at most one context | local | `JUNO_PREFIX_CACHE_TOKENS` | Prompt positions of finished requests kept for reuse by later prompts that start the same way; `0` turns sharing off |
| `--session-dir PATH` | (none) | cluster, local | `JUNO_SESSION_DIR` | Directory for explicit session saves and restores over REST. See [Chapter 13.4](#ch-13-4) |
| `--context-shift on\|off` | `off` | local | `JUNO_CONTEXT_SHIFT` | Continue a request that fills the context by dropping its oldest tokens. Cluster launches refuse `on`. See [Chapter 13.3](#ch-13-3) |
| `--health` | (off) | cluster, local, lora | | Start the health-monitor sidecar in this JVM. See [Chapter 3.10](#ch-3-10) |
| `--health-port N` | `8081` | cluster, local, lora | `HEALTH_PORT` | Sidecar port, and the port cluster nodes report to |

## LoRA

| Flag | Default | Commands | Description |
|------|---------|----------|-------------|
| `--lora-play PATH[:SCALE][,PATH[:SCALE]...]` | (none) | cluster, local | Apply one or more trained `.lora` adapters at inference (read-only); a bare path has scale `1.0`. Env `LORA_PLAY_PATH`. See [Chapter 4.4](#ch-4-4) |
| `--lora-serve NAME=PATH[:SCALE][,...]` | (none) | cluster, local | Load `.lora` adapters that each request picks by name (`x_juno_loras`; native `loras`); a request without it gets the base model plus any `--lora-play` adapters. Refused with `lora` and `--session-dir`. Env `LORA_SERVE`. See [Chapter 4.4](#ch-4-4) |

`lora` command only:

| Flag | Default | Description |
|------|---------|-------------|
| `--lora-path PATH` | `<model>.lora` | Adapter checkpoint (auto-loaded if it exists) |
| `--lora-rank N` | `8` | Low-rank bottleneck dimension |
| `--lora-alpha F` | equal to rank | Declared alpha (standard scale = alpha/rank; rsLoRA = alpha/sqrt(rank)) |
| `--lora-mode` | `lora` | `lora`, `dora` or `qa-lora` |
| `--lora-group-width N` | `0` (auto) | QA-LoRA group width; auto is 32 for Q4_K/Q5_K and 16 for Q6_K |
| `--lora-merge M` | | Merge policy: `f32-preserve`, `source-type-projected` or `sidecar-only`. See [Chapter 4.5](#ch-4-5) |
| `--lora-scaling` | `standard` | `standard` or `rslora` |
| `--lora-init` | `kaiming-uniform` | `kaiming-uniform` or `legacy-normal` |
| `--lora-lr F` | `1e-4` | Peak / base AdamW learning rate |
| `--lora-max-iters N` | `50` | Max training passes per `/train`, `/train-qa`, or `/train-file-qa` (safety cap) |
| `--lora-loss-target-text F` | `1.8` | Stop `/train` when the mean loss of a pass is at or below F |
| `--lora-loss-target-qa F` | `0.5` | Stop `/train-qa` / `/train-file-qa` when the mean loss of a pass is at or below F |
| `--lora-steps N` | (none) | Alias for `--lora-max-iters` (`/train` cap) |
| `--lora-steps-qa N` | `50` | Max passes for `/train-qa` / `/train-file-qa` |
| `--lora-early-stop F` | `0.25` | Overfit guard: stop when the mean loss of a pass is below F (set 0 to disable) |
| `--lora-targets SPEC` | `qv` | `qv`, `all` / `all-linear`, or comma-separated keys (`wq,wk,wv,wo,wgate,wup,wdown`) |
| `--lora-gradient-accumulation N` | `1` | Chunks accumulated per optimizer update (token-weighted) |
| `--lora-max-grad-norm F` | `1.0` | Global L2 clip after token normalization; `0` disables clipping |
| `--lora-lr-schedule M` | `constant` | `constant` or `cosine` (warmup then cosine decay) |
| `--lora-warmup-steps N` | `0` | Warmup optimizer updates for the cosine schedule |
| `--lora-min-lr F` | `0` | Cosine floor learning rate |
| `--lora-weight-decay F` | `0.01` | Decoupled AdamW decay on A only |
| `--lora-plus-ratio F` | `1.0` | B/A learning-rate ratio (`1.0` is ordinary LoRA) |
| `--lora-dropout F` | `0` | Train-only inverted dropout on the LoRA branch input |
| `--lora-seed N` | `42` | Seed for init, validation split, dropout masks, and corpus caps |
| `--lora-validation-split F` | `0` | Fraction of units held out (`0` disables) |
| `--lora-validation-patience N` | `0` | Validation checks without improvement before stop |
| `--lora-validation-min-delta F` | `0` | Minimum validation improvement to reset patience |
| `--lora-chunk-tokens N` | `32` | Truncated-BPTT window size; use `128` for large `/train-file` runs |
| `--lora-max-train-tokens N` | `0` | Cap on supervised prediction tokens per train (`0` is unlimited); seeded whole-chunk subsample |
| `--lora-train-device auto\|gpu\|cpu` | `auto` | Training device; `gpu` fails closed when no GPU is available |
| `--lora-microbatch N` | `8` | Frozen GEMM width 1..128 on the GPU; `1` = FP16 sequential |
| `--profile-model ID\|PATH` | off | Embedding model (an `embedding` id of the model list, or a GGUF path): dataset report before each training command, adapter profile on `/save` ([Chapter 4.3](#ch-4-3)); refused outside `./juno lora` |
| `--profile-duplicates M` | `cosine:0.95` | Near-duplicate pairs: `cosine:F` (every pair at cosine >= F) or `top:K` (the K most similar pairs) |
| `--profile-clusters M` | `groups:auto` | Clusters: `groups:auto` (threshold = the set's 75th-percentile pairwise cosine), `groups:F`, or `kmeans:K` (seeded by `--lora-seed`) |

Training ignores `--mmq` and `--gpu-attention`, and keeps float KV whatever `--cache-type-k/-v`
say; the REPL prints a warning for each. See [Chapter 4.3](#ch-4-3).

## `merge`-specific flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model-path PATH` | (none) | Source GGUF or llamafile (required) |
| `--lora-path PATH` | `<model>.lora` | Trained adapter checkpoint |
| `--output PATH` | `<model>-merged.gguf` | Output file (always plain GGUF). An output that names the model file or the checkpoint, however it is spelled, is refused |
| `--heap SIZE` | derived | JVM heap, sized from the model file when not given |

## `test`-specific flags

| Flag | Default | Description |
|------|---------|-------------|
| `--multi-turn-min-prompt-tokens N` | `21` | Fewest prompt tokens check 5 (multi-turn context) accepts for its three-message conversation. A compact chat format renders it in fewer: DeepSeek-R1-Distill files take 20. See [Chapter 3.7](#ch-3-7) |

## `quantize`-specific flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model-path PATH` | (none) | Source GGUF or llamafile with F32, F16 or BF16 weights (required) |
| `--type TYPE` | (none) | Target format (required): `Q8_0`, `Q6_K`, `Q5_1`, `Q5_K`, `Q5_0`, `Q4_1`, `Q4_K`, `Q4_0`, `Q3_K` or `Q2_K`, case ignored; an IQ type, F32, F16, BF16 or any other name is refused ([Chapter 3.1](#quantize-command)) |
| `--output PATH` | `<model>-<TYPE>.gguf` | Output file (always plain GGUF). An output that names the model file, however it is spelled, is refused |
| `--heap SIZE` | `4g` | JVM heap; the source is read through a mapping, so the default serves any model size |

`lora-import` takes `--gguf PATH`, `--out PATH` and an optional `--alpha F`; `gguf-info` takes
`--model-path` and `--mmproj-path` (or the same as positional arguments); `health` takes the flags
in [Chapter 3.10](#ch-3-10).

## Environment variables

Besides the per-flag variables in the tables above:

| Variable | Effect |
|---|---|
| `JAVA_HOME` | JDK used by the launchers |
| `LORA_PATH`, `LORA_RANK`, `LORA_ALPHA`, `LORA_LR`, `LORA_MAX_ITERS`, `LORA_LOSS_TARGET_TEXT`, `LORA_LOSS_TARGET_QA`, `LORA_STEPS`, `LORA_TARGETS`, `LORA_GRADIENT_ACCUMULATION`, `LORA_MAX_GRAD_NORM`, `LORA_CHUNK_TOKENS`, `LORA_MAX_TRAIN_TOKENS`, `LORA_TRAIN_DEVICE`, `LORA_MICROBATCH` | The `lora` flags of the same name |
| `JUNO_NODE_LOG_DIR` | Folder where each forked cluster node appends its standard error (`node-1.log`, ...) and a crashing JVM writes its error file. See [Chapter 3.4](#ch-3-4) |
| `JUNO_JFR_SETTINGS` | JFR settings file for every recording, in place of the bundled one. See [Chapter 7.1](#ch-7-1) |
| `JUNO_JVM_OPTS` | Extra JVM options the launchers pass through |
| `JUNO_MODELS_DIR` | Model directory of the model store and of `--hf` downloads, in place of `~/.cache/juno/models`. See [Chapter 3.11](#ch-3-11) |
| `HEALTH_STALE_MS`, `HEALTH_WARN`, `HEALTH_CRITICAL` | Settings of the `health` command |
| `JUNO_PREFILL_REGION=off` | Keep every prefill window on the op-at-a-time GPU path, for comparison; forwarded to cluster nodes |
| `JUNO_BATCH_DECODE_REGION=off` | Keep batched decode on the host-driven path, for comparison; forwarded to cluster nodes |

## System properties

Passed as `-Dname=value` (through `JUNO_JVM_OPTS` with the launchers):

| Property | Effect |
|---|---|
| `juno.gpu.backend=cuda\|rocm\|auto` | GPU vendor selection (default `auto`: CUDA, then ROCm) |
| `juno.gpu.device=N` | GPU device index (default `0`; the older `juno.cuda.device` is still read) |
| `juno.threads=N` | Same as `--threads` for an embedding application |
| `juno.mmapWeights=auto\|on\|off` | Same as `--mmap-weights` for an embedding application |
| `juno.ggufRopeFix=true\|false` | Same as `--ggufRopeFix` for an embedding application |
| `juno.encoderGelu=tanh\|exact` | Same as `--encoderGelu` for an embedding application |
| `juno.encoder.batchRows=N` | Most tokens an embedding model stacks into one pass over its weights (default 512; 1 encodes each input alone). See [Chapter 5.5](#ch-5-5) |
| `juno.cpu.integerKernels=false` | Use the float-activation CPU kernels instead of the integer kernels |
| `juno.cpu.integerWidth=auto\|128\|256` | Lane width of the CPU integer kernels; `auto` selects 128 |
| `juno.kv.reclaimPeriodMs=MS` | Idle KV page reclaim period under `continuous` (default one minute; `0` turns reclaim off) |
| `juno.jfr.settings=PATH` | Same as `JUNO_JFR_SETTINGS` for a bare `java -jar` run |
| `juno.models.dir=PATH` | Same as `JUNO_MODELS_DIR`, and read before it |
| `juno.live.multiTurnMinPromptTokens=N` | Same as `./juno test --multi-turn-min-prompt-tokens` for `ModelLiveRunner` and `ModelLiveRunnerIT` (`mvn verify -Pintegration -Djuno.live.multiTurnMinPromptTokens=20`) |
| `node.bind=ADDRESS` | Interface a standalone node listens on (default: every interface) |

`juno.simd.pool.size` is no longer read; a run that sets it stops with an error naming
`--threads`. An invalid value of any property above stops startup with an error naming it.

## GPU backend selection for LoRA

For the `lora` command, an unset `JUNO_USE_GPU` means Juno tries the GPU (CUDA first, then ROCm)
when available. Set `JUNO_USE_GPU=false` or pass `--cpu` to force the CPU under
`--lora-train-device=auto` (the default). Use `--lora-train-device=gpu` to fail closed when no GPU
is available, or `--lora-train-device=cpu` to force the CPU.

With GPU LoRA, the default `--lora-microbatch 8` uses FP32 resident GEMM for frozen linears; set
`1` for sequential GEMV with FP16 residency, or let the out-of-memory retry drop to 1. Phi-3.5 on
an 8 GB card should use `--lora-microbatch 1` rather than `JAVA_TOOL_OPTIONS=-Djuno.lora.microbatch=1`.

## See also

- [Chapter 3.1 -- Commands](#ch-3-1)
- [Chapter 13.6 -- GPU Tuning](#ch-13-6)
- [Chapter 3.5 -- LoRA Mode](#ch-3-5)

---

[<- 3.1 Commands](#ch-3-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.3 Local Mode ->](#ch-3-3)
