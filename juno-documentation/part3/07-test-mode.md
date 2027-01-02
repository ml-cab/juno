(ch-3-7)=
# 3.7. Test Mode

`./juno test` runs 12 automated checks against a real GGUF file and exits `0` if all pass or `1`
if any fail. It is the fastest way to confirm a build works end to end on real weights before
relying on it.

```bash
./juno test --model-path /path/to/model.gguf
```

**Windows (Command Prompt):**

```bat
juno.bat test --model-path models\model.gguf
```

| # | Check | What it shows |
|---|---|---|
| 1-6 | hello greeting; no raw SentencePiece markers; question response; greedy determinism; multi-turn context; FLOAT16 pipeline | A pipeline-parallel cluster loads the model and answers sensibly and reproducibly |
| 7-8 | tensor-parallel generation; tensor-parallel greedy determinism | The same for a tensor-parallel cluster |
| 9 | long-prompt prefill, both schedules | A long prompt prefills in windows (`static`) and in chunks (`continuous`) and starts with the same token as the reference |
| 10 | context shift past the context limit, both schedules | A request runs past a small context limit with shifting on |
| 11 | session save and restore across a cluster restart, pipeline and tensor | A saved session restores on a new cluster and continues as the uninterrupted one |
| 12 | prompts shared across requests, both schedules | A request whose prompt starts like a finished one reuses its KV and replies the same |

On an embedding model (`bert`, `nomic-bert`) six checks run instead, in local mode on the CPU: the file
loads as an encoder; a text embeds to a unit-length vector of the model's width; a question scores its
answer above an unrelated text; a text over the context is refused naming the limit; text generation is
refused naming the model; the REST server answers `/v1/embeddings` and refuses chat completions.

Every prompt is formatted with the model's own chat template, chosen as `./juno local` chooses it (see
[Chapter 3.9](#ch-3-9)). Check 1 samples with a fixed seed, so a rerun on the same machine gives the same reply.

Check 5 asks for at least 21 prompt tokens for a fixed three-message conversation, so it fails when the history
is dropped. A compact chat format renders the same conversation in fewer tokens: the DeepSeek-R1 format takes
20. Set the bar with `--multi-turn-min-prompt-tokens`:

```bash
./juno test --model-path DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf --multi-turn-min-prompt-tokens 20
```

The checks run on the GPU when one is present and on the CPU otherwise. Checks 9, 10 and 12 print the
backend they ran on (`backend=cuda`, `backend=rocm` or `backend=cpu`). Check 9 repeats its comparison with
a 2048-token prompt on CUDA only; elsewhere its line ends with `2048-token leg runs on CUDA only`.

The three nodes of check 11 share one GPU. Where they would not all fit, both clusters get the same
`--gpu-layers` count, one at which they do, and the check's line gives it (`gpu-layers 28, so three nodes
fit on one GPU`). A count set with `JUNO_GPU_LAYERS` is used as it is.

They are the same checks the `ModelLiveRunnerIT` integration test runs, so `./juno test` and
`mvn verify -Pintegration` agree.

This is distinct from the Maven-driven unit and integration test suites, which run without a
real model file. See [Build and test](#ch-8-1) for the full test matrix.

## See also

- [Chapter 3.1 -- Commands](#ch-3-1)
- [Chapter 8.1 -- Build and Test](#ch-8-1)

---

[<- 3.6 Merge Mode](#ch-3-6) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [3.8 Diagnostics and Tracing ->](#ch-3-8)
