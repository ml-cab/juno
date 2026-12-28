(ch-8-3)=
# 8.3. Hardware Validation Kit

The hardware validation kit runs Juno's checks and readings on a machine other than a developer's,
with one command on Windows, Linux or macOS, and returns one zip of results. It is meant for
volunteers with hardware the maintainers lack: another CPU vector width, an AMD GPU, Windows,
macOS, arm64. It lives in its own public repository,
[`juno-test-kit`](https://github.com/ml-cab/juno-test-kit), whose README is the tester's guide.

The tester needs JDK 25+ and Maven 3.8+ and nothing else: the launcher is a Java source file the
JDK runs before anything is built. It checks the JDK, Maven, free disk and network, builds Juno and
the kit, detects the machine (OS, CPU and its feature flags, the JVM's vector widths, RAM, GPUs and
Juno's own CUDA and ROCm probe), and lists each probe as runnable or not, with the reason.

```bash
./juno-kit.sh                          # asks what to run (juno-kit.bat on Windows)
./juno-kit.sh --suite quick --yes      # TinyLlama only, no questions
./juno-kit.sh --plan --suite all       # what would run, the time, the downloads; writes nothing
./juno-kit.sh --list                   # every probe and model, with what this machine can run
./juno-kit.sh --budget 2h --suite all  # the highest-priority probes that fit in two hours
./juno-kit.sh resume juno-kit-results/<run dir>   # continue an interrupted run
./juno-kit.sh pack juno-kit-results/<run dir>     # zip a run, finished or not
# -> juno-kit-results/juno-kit-results-<os>-<architecture>-<cpu>[-<gpu>]-<UTC>.zip
```

| Suite | Contents | Downloads |
|---|---|---|
| `quick` | TinyLlama 1.1B: environment, live checks, consistency, grammar, long prompt, CPU hot path, quality, throughput readings, load time and memory with weights read and mapped, GPU residency and packed K-quant, the launcher; all-MiniLM-L6-v2: the embedding model probe | 661 MiB |
| `cpu` | Every CPU probe on the kit's models: unit tests, live checks per family, tools, context policy, schedules, LoRA train, play and merge, vision, the three embedding models (`embed.*`), load time and memory with weights read and mapped (`cpu.mapped-load.*`), live checks and quality on Llama-3.2-1B in Q4_0, Q4_1, Q5_0 and Q5_1, live checks on Llama-3.2-1B in the nine IQ formats, `./juno quantize` from TinyLlama 1.1B F16 to each format it writes with the mean NLL of every output against the source (`quantize.*`), TinyLlama 1.1B in BF16 against F16 (`bf16-weights.*`) | about 22 GiB |
| `gpu` | The same surfaces on the GPU, the `gpu` and `rocm` unit-test groups, and the mean NLL on CUDA against the CPU (`gpu.quality.*`) of the Llama-3.2-1B block-format files and its IQ4_XS and IQ4_NL files, and TinyLlama 1.1B in BF16 against F16 on CUDA | about 18.5 GiB |
| `all` | `cpu` and `gpu` | about 22 GiB |
| `custom` | `--probes id,...` | as needed |

`--plan` prints the expected time for the machine it runs on before anything starts.

## What a run does

Each probe is a check (pass or fail) or a reading (median, minimum and maximum of its
repetitions), run in a fresh JVM with Juno's runtime flags and a timeout. A failure, crash or
timeout is recorded with its log and the run continues; a checkpoint after every probe lets
`resume` skip what finished. A reading whose repetitions spread by more than 15% of the median, or
one taken while other processes used the CPU or GPU, is re-run up to twice and then marked
`NOISY` rather than scored. A reading is only ever compared with another reading of the same run
(two kernel widths, a flag on and off), never with another machine's throughput.

While each probe runs, the kit samples how much of the machine other programs use, and records
the amounts only, never which programs they were:

| Amount | How it is sampled |
|---|---|
| CPU | The machine's CPU time less the probe's processes and the kit, every second |
| GPU | Mean utilization over the samples taken while none of the probe's processes is on the GPU: just before a GPU probe starts, and throughout a probe that stays off it |
| GPU memory | Median of the device memory in use less what the probe's processes hold, the desktop's included; needs per-process memory from `nvidia-smi`, which Windows does not report |
| RAM | Median of the memory in use (total less available) less the anonymous and shared memory resident in the probe's processes and the kit, the operating system's included; Linux only |

`report.html` gives these for each probe, and both reports give them for the whole run on the
host's "Other load" line: CPU and GPU averaged over the probes' time, memory the largest probe's
median. A probe during which another program used the GPU names the GPU amounts beside its
warning.

Models are the kit's list (five text-generation models, Llama-3.2-1B in the four 32-weight block
formats Q4_0, Q4_1, Q5_0 and Q5_1 and in the nine IQ formats IQ1_S to IQ4_NL (the IQ2_S weights from the
IQ2_M file), TinyLlama 1.1B Chat in F16 (the source of the quantize and BF16 probes), a vision model and three embedding
models), fetched and verified by Juno's model store
([Chapter 3.11](#ch-3-11)): each is one file in a model repository (the default, `HF`, is the
Hugging Face Hub), pinned to a commit, a size and a SHA-256; the default model is TinyLlama 1.1B
Chat Q4_K_M. `./juno-kit.sh --list` shows every model with its repository and download URL and
marks the default. Downloads go to the model directory, `~/.cache/juno/models` (`--cache-dir` or
`JUNO_MODELS_DIR` moves it), shared with Juno and the cookbook through its `verified.json`.

A run that passes on a model, in the kit's checkout, adds the model and the host to
`assets/complete-models.json`, and so does `./juno-kit.sh ingest` for a run sent back: a model
passes on a backend (CPU or GPU) when every probe of that backend that used it ended PASS or DONE.
The file lists every model Juno has passed on, with each host and backend. The zip holds a
manifest (kit version, Juno commit, suites, hardware), a result and a log per probe, the unit-test
reports, and the same results twice for reading: `report.html` and `SUMMARY.txt`, each opening with
the verdict and what needs attention. The architecture in the file name is the instruction set,
`x86_64` for every 64-bit Intel or AMD CPU and `arm64` for Arm. In every packed file the user name, home directory, host
name and IP and MAC addresses are replaced with placeholders; JFR recordings are not packed;
nothing is uploaded. Send the zip as the kit's README describes.

## See also

- [Chapter 8.1 -- Build and Test](#ch-8-1)
- [Chapter 8.2 -- GPU Tests](#ch-8-2)
- [Chapter 7.2 -- Performance Methodology](#ch-7-2)

---

[<- 8.2 GPU Tests](#ch-8-2) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [9.1 License and Patents ->](#ch-9-1)
