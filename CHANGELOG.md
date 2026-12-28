## Status 

**Session 184** - Native CPU kernels on Linux x86-64: VNNI byte dot products, AVX2 below them, the Java kernels as fallback

- Matmuls over Q4_K, Q5_K, Q6_K and Q8_0 weights run a native library carried in the jar, for generation, decode batches and
  prefill. Juno checks the CPU once at startup: AVX-VNNI, else AVX2 with FMA and F16C, else the Java integer kernels. Nothing
  is installed or compiled by the user; Windows, macOS and ARM run the Java kernels (chapter 13.7).
- `-Djuno.cpu.nativeKernels=auto|off|avx2|vnni` chooses; a level the host cannot run stops with an error naming the property. A
  forced `-Djuno.cpu.integerWidth` selects the Java kernels. The startup line names the level, or why there is none.
- A row's result is the same bits in every batch, as a single request and in prefill. Against the Java kernels results differ by
  float rounding, so a greedy reply can differ from the previous version's.
- An embedding application should pass `--enable-native-access=ALL-UNNAMED` (chapter 1.3).
- The sources and their build script are in `node/src/main/native`; the built library is committed, as the PTX kernels are.
- Tests: `CpuNativeKernelsTest` covers the choice and its refusals, agreement with the Java kernels at each level and format, the
  largest products, bits that do not depend on batch, row range or weight memory, NaN, bounds, and the entry points.

---

**Session 183** - The CPU integer kernels run at the CPU's own width: 256-bit by default on AVX2 and wider

- Juno checks the CPU once at startup and runs the widest integer kernels it supports: 256-bit lanes where the CPU has 256-bit
  integer instructions, 128-bit lanes on any other, the float-activation kernels in a JVM without `jdk.incubator.vector`.
  Generation and prefill use the same width. `-Djuno.cpu.integerWidth=128` or `256` forces it; the startup line names the
  width. 128-bit was the default on every CPU before (chapters 3.2, 13.7).
- The 256-bit prefill kernel is reworked: it widened and scaled its sums as often per weight as the 128-bit kernel, on vectors
  twice as wide, and was the slower of the two on CPUs with efficiency cores. Each vector now holds two groups of weights.
- Corrected: in some JVMs the 256-bit prefill kernel allocated on every call. Its methods are now small enough for the JIT compiler
  to keep every vector in a register.
- Corrected: in some JVMs the 256-bit Q4_K generation kernel allocated on every token, which cut generation to about a third of its
  speed. The generation kernels of both widths no longer call a method on a vector carried around a loop; results are unchanged.
- A prompt of a few tokens prefills more slowly at 256 bits than at 128 (chapters 13.7, 13.9).
- On a CPU with AVX2 or wider a greedy reply can differ from the previous version's: the wider kernels add in another order.
- Tests: `CpuIntegerWidthTest` covers the choice; `CpuKernelVectorEscapeTest` measures allocation at each width in a JVM of its
  own and holds the prefill and generation kernels to the rule for vectors carried around a loop.

---

**Session 182** - Every streamed chat reply opens with the assistant role and the AI disclosure, also for a repeated prompt

- Corrected: on the static schedule, a streamed `/v1/chat/completions` reply lost its first chunk when the whole prompt
  was already in the KV cache (the same prompt sent again, by any client). That chunk carries `"role": "assistant"` and
  `x_juno_ai_disclosure`. The text of the reply was complete. The continuous schedule was not affected.
- `TokenConsumer.onPrefillComplete` is now called once for every request, also when nothing had to be prefilled; the
  console prints its `bot>` prefix for such a reply too.
- Tests: `StreamOpeningChunkTest` (repeated prompts, several clients at once and the disclosure opt-out, over HTTP, on
  both schedules).

---

**Session 181** - Generation stops when a streaming client disconnects; a damaged GGUF file is refused in one line

- Closing the connection of a streaming request (`/v1/chat/completions`, `/v1/inference/stream`, `/v1/vision/chat`) ends
  its generation, usually within a token or two, on the static and the continuous schedule. Only that request ends; with
  `n` above 1 all its choices do. A session keeps its prompt for the next turn. Cancelling the future returned by
  `RequestScheduler.submit` does the same. Blocking requests, and streaming requests with `tools`, write nothing until
  the reply is complete and still run to their end. Chapter 5.3.
- `GgufReader` checks every length, count and size in a model file against the file before reserving memory. A damaged
  or incomplete file is refused by name, with the position, where it used to fail with an out-of-memory or buffer
  error; `./juno`, `merge` and `gguf-info` print one `ERROR:` line and exit with status 1.
- Corrected: the stream writers caught an exception that a servlet writer never throws, so a closed connection went
  unnoticed. All event streams now go through `SseWriter`.
- Tests: `GenerationCancelTest` (single, static batch, continuous, a session's prompt, requests cancelled while waiting
  or in prefill), `StreamDisconnectTest` (three routes over HTTP), `GgufReaderDamagedFileTest` (lengths, counts,
  dimensions, a header cut at every byte, missing weights).

---

**Session 180** - Juno says what a model's weights will take on the GPU before it uploads them; BF16 models run; an adapter no longer doubles GPU memory

- Before the first layer goes up, the log states the device memory the weights will take, counted matrix by matrix at the size
  each has on the card, and `--gpu-layers auto` stops by the same figure. It left out the first layer and, on LLaMA-family
  models, the output projection.
- A file in a format without a packed GPU kernel (Q4_1, Q5_0, Q5_1, every IQ format but IQ4_NL) is announced once at startup: which
  formats are expanded to FP16, why, and the bytes per weight in the file and on the device.
- Corrected: Phi-3 and Qwen3 models kept no device memory free for the forward pass, so on a card their weights nearly filled the
  first wide prompt ended the request with an out-of-memory error. They now stop the upload in time, as LLaMA-family
  models do, and a batched matmul that finds no memory finishes on the CPU.
- Phi-3 and Qwen3 models keep their output projection packed on the GPU instead of expanding it to FP16. Replies can change in
  wording: the packed kernel rounds activations to 8 bits, as for every other packed matrix.
- Corrected: BF16 weights, listed as supported, ended the process at the first matmul. They now run on the CPU, and on the GPU as
  FP16. A GPU upload refuses a weight beyond the FP16 range (65504) with an error that names `--cpu`.
- `--lora-play` and `--lora-serve` hold the weights on the GPU as plain inference does: packed, or FP16 without a packed kernel.
  They were FP32, and Phi-3 and Qwen3 kept nothing packed. Replies can change in wording.
- Corrected: on LLaMA-family models, an adapter on projections other than Q and V (`--lora-targets all`) was left out while a
  prompt was read as a batch, and so were the Q, K and V biases. Replies through such an adapter change.
- `./juno cluster` accepts `--gpu-layers`, `--mmq` and `--gpu-attention` and passes them to every node. The documentation listed them;
  the launcher refused them.
- Corrected: check 11 of `./juno test` could fail on a GPU its three nodes overfilled, with the session restored correctly: the
  clusters before and after the restart placed layers or attention differently. Both now get one layer count at which every
  node fits, and the check's line gives it (chapter 3.7).
- Every help text and chapter now names the formats `--mmq` keeps packed (Q2_K to Q6_K, Q8_0, Q4_0, IQ4_NL).
- Tests: `WeightUploadPlanTest`, `UploadStopRuleTest` and `HandlerUploadReserveDeviceTest` cover the budget and the reserve on a card
  made small, `ExpandedWeightsNoticeTest` the notice, `OutputProjectionResidencyDeviceTest` the packed output projection against its float
  matrix, `Bf16WeightsTest` and `Bf16WeightsDeviceTest` a BF16 model against its F16 copy on three architectures,
  `LoraPlaybackResidencyDeviceTest` and `LoraPlaybackWindowTest` playback, `ClusterNodeSettingsTest` and `PackedWeightsHelpTest` the
  cluster flags and the help texts, `SharedDeviceLayersTest` the layer count for nodes that share a GPU.

---

**Session 179** - Measure retrieval on your own documents: the `eval` package, `./juno ret-eval` and an HTML report

- `cab.ml.juno.retrieval.eval`: `QuestionSets` reads questions of known answer (question, answering files, a phrase of
  the answer; tab-separated), `Evaluation` scores each mode, with or without a reranker, through a `Retriever` over
  indexes built once, `Report` gives top-1, top-5, mean reciprocal rank and every rank, and `HtmlReport` writes one
  self-contained file (no script, no external resource). `Fitting` and `fitWhileIndexing` split passages a model
  refuses, each part embedded once.
- `./juno ret-eval --docs DIR --questions FILE` (and `juno.bat ret-eval`): the same from the console, with `--model`,
  `--reranker`, `--modes`, `--candidates`, `--words`, `--out` and `--validate` (the questions checked, no model loaded);
  exit codes 0, 1 and 2. Files under folders starting with `_` or `.` (`_build`, `.git`) are not read, and the counts
  of files read and skipped are printed. Chapters 3.1, 5.7 and 13.9; release notes.
- Tests: `QuestionSetsTest`, `FittingTest`, `EvaluationTest` (hand-computed ranks, arms, fitting while indexing),
  `HtmlReportTest` (well-formed, escaped, nothing fetched), `RetrievalEvalMainTest` (flags, refusals, skipped folders);
  `RetrievalLiveTest` with `mvn test -pl retrieval -Plive` on the store models (prefixes, unit length, the automatic
  mode, a reranker refusal naming the passage). The same text embedded twice can differ in the last bits (the encoder
  sums in parallel): the live test compares vectors by cosine.

---

**Session 178** - The private RAG, ticket triage and adapter router showcases on `retrieval`; private RAG searches codes by keyword

- Private RAG (chapter 14.6) retrieves through `Retriever` in the automatic mode: a question holding a code, flag or
  name also runs keyword search, fused with the embedding order, before the reranker; other questions rank as before.
  Its passages come from `retrieval`'s `Chunker`, and its own chunker, vector index and fusion are gone.
- Ticket triage computes its centroids and cosines with `Vectors`, and the adapter router embeds through
  `retrieval`'s `Embedder`; both behave as before.
- Tests: private RAG's handbook bar is unchanged (answering section in the top 5 for all 14 questions, first for at
  least 12); a new check over the handbook plus an IT page finds the section for three questions that hinge on a
  code (top 5 for all, first for at least 2).

---

**Session 177** - `Retriever`: keyword and vector search behind one call, automatic mode by default, `JunoPlayer` adapters

- `Retriever` (`cab.ml:retrieval`): `add` embeds a passage as a document and indexes it both ways, `delete` removes it
  from both, `search` builds the rankings of its `Mode`, fuses them by reciprocal rank, fuses a reranker's order in when
  one is set, and returns the best hits. `RetrieverOptions`: candidates 20, hits 5, fusion constant 60, `Mode.AUTO`.
- `Mode`: `VECTOR`, `KEYWORD`, `HYBRID`, and `AUTO`, the default: keyword search joins only for a query that holds an
  identifier, so plain prose gets exactly the vector result.
- `Embedder` (`embedQuery`, `embedDocument`, `embedRaw`) and `Reranker` interfaces; `PlayerEmbedder.of(SupportedModel,
  JunoPlayer)` adds the store entry's query and document prefixes, `withPrefixes` and `raw` for other cases;
  `PlayerReranker` over a reranker model. `Vectors` (`dot`, `unit`, `requireSameModel`); `Indexes`, the one place the
  in-memory indexes are chosen.
- A passage the embedding model refuses, or a query and passage pair over a reranker's input, is refused naming the
  passage id; nothing of a refused passage is indexed, and no text is cut.
- `cab.ml:retrieval:tests`: `KeywordIndexContract` and `VectorIndexContract`, the contract every index implementation
  passes. Documentation: chapter 5.7 (Retrieval); 1.3, 2.6 and 13.9 updated.
- Tests: `RetrieverTest` (modes, prefixes by role, AUTO against VECTOR and HYBRID, rerank and keep, delete, refusal,
  options), `VectorsTest`, `PlayerEmbedderTest`, the two contracts on `Bm25Index` and `ExactVectorIndex`.

---

**Session 176** - New module `retrieval`: keyword search beside exact vector search, rank fusion, in one JVM

- `cab.ml:retrieval` (in `juno-bom`): `KeywordIndex` and `VectorIndex` interfaces, both with `add`, `delete`, `search` and
  `size`; `Bm25Index` (BM25, `k1` 1.2, `b` 0.75, deleted passages filtered at once and removed from the statistics by
  `compact()`); `ExactVectorIndex` (dot product over every vector, best `k` kept in a bounded heap, refuses a query of
  another embedding model or dimension); `Fusion.rrf` (reciprocal rank fusion); `QueryShape.hasIdentifier`, which tells
  a query holding a flag, path, error code or class name from plain prose; `Chunker`.
- `Tokens` keeps an identifier whole beside its parts (`ERR_4021` gives `err`, `4021` and `err_4021`), so a keyword
  search finds exact flags, fields and codes that an embedding model treats as noise.
- `Chunker`, taken from the private RAG showcase, now keeps the text before a file's first `##` section (under the
  file's `#` title), gives repeated section headings distinct ids (`_2`, `_3`), and takes a word limit
  (`chunks(file, text, maxWords)`): 200 words can exceed a 512-token embedding model on text dense with identifiers.
- Tests: `TokensTest`, `QueryShapeTest`, `FusionTest`, `Bm25IndexTest` (identifier search, rarity, length
  normalization, delete, compact equals a fresh index), `ExactVectorIndexTest` (exact top-k, insertion-order ties,
  model and dimension checks, delete), `ChunkerTest` (sections, paragraphs, preamble, repeated headings, word limit).

**Session 175** - TinyLlama, Phi-2 and moondream2 files are tokenized as the models were trained; long prompts encode in milliseconds

- Corrected: a SentencePiece file whose merge scores are all zero merged the leftmost pair first, so it fed the model
  tokens it was not trained on. Most public TinyLlama 1.1B Chat GGUFs are such files. Juno now ranks their merges by
  `tokenizer.ggml.merges`, which orders them exactly as the scores did. The same text gives other, usually fewer, tokens:
  `usage.prompt_tokens` and replies change on these files, and the answers of a LoRA adapter trained on one can shift.
  Files that carry scores are unchanged.
- Corrected: LoRA training compared its loss target and overfit guard with the loss of a pass's last optimizer update,
  which can hold only the end of the last example and no token of its answer. Every training command now compares them
  with the mean over all scored tokens of the pass, and reports that mean (`finalTrainLoss` of
  `POST /v1/lora/train-file-qa` too). The number of passes to a target changes for every model. The default QA target
  (`--lora-loss-target-qa`, `/train-qa`, `/train-file-qa` and the REST trainer) is 0.5, from 1.2: TinyLlama 1.1B
  Chat did not yet recall a single trained fact at a mean of 1.2. The REPL suggests raising the target, not lowering
  it, when training ends above it.
- Corrected: encoding a long prompt with a SentencePiece vocabulary took time that grew with the square of its length,
  seconds for a few thousand words. The merges now run through a queue; the token ids are the same. The search for control
  tokens, quadratic for a chat of many turns on Llama 3 vocabularies, reads the text once.
- Corrected: phi-2 and moondream2 files hold GPT-2's vocabulary and do not declare its split, so their text was merged
  whole. They now take that split, and their added pieces for runs of spaces and tabs are matched. Line breaks around
  moondream2's `Question:` and `Answer:` give other tokens, so `usage.prompt_tokens` and replies can change.
- Corrected: a control token written in a text is one token whatever it looks like (`[PAD]`, `[INST]` where a file declares
  them control); only pieces of the form `<...>` were. A literal `<unk>` is one token on files that declare the piece
  "unknown" too.
- Corrected: the ModernBERT reranker's added pieces for runs of spaces are matched, so a text with two spaces in a row gives
  the tokens the model was trained on.
- The tokenizer load line and `./juno gguf-info` (new section "Tokenizer") say what ranks a file's merges and which
  pre-tokenizer split applies, why the file is refused, and when it declares `tokenizer.ggml.add_space_prefix = false`,
  which is not followed.
- Documented: merge order and leading mark of SentencePiece vocabularies, and the split of Phi-2 files (chapter 3.9);
  `<s>` and `</s>` inside a text stay ordinary characters (chapter 13.9).
- Tests: `TokenIdParityLiveTest` holds every generation vocabulary on disk, and the ModernBERT reranker's, to ids from
  sources other than Juno, 66 texts each; `KnownTokenIdDivergenceLiveTest` pins the deliberate differences.
  `ZeroScoreMergeOrderTest` covers the merge order, `QueuedMergesTest` and `QueuedMergesLiveTest` the queue and
  `SpecialPiecesTest` the search against the loops they replaced, `Phi2VocabularySplitTest` and `LeadingSpacePrefixTest`
  the split and the mark, `JunoPlayerPromptTokensLiveTest` the Java facade, and `GatePromptIdsLiveTest` the benchmark
  prompts' ids: one LoRA training phrase changed with the correction. `PreTokenizerParityLiveTest` looks in the model
  directory, where it runs; it was skipped before. `LoraTrainingLoopTest` holds a pass's loss and its stop to the mean
  of the pass.

---

**Session 174** - `./juno test` names the backend its checks ran on

- Corrected: checks 9, 10 and 12 of `./juno test` printed `backend=cpu` on a ROCm GPU, because the label only told
  CUDA from everything else. It now names the backend the check ran on: `cuda`, `rocm` or `cpu` (#91).
- Corrected: on ROCm, check 9 said its 2048-token leg was "not run on the CPU backend". That leg runs on CUDA only,
  and the line now says so (chapter 3.7).
- Tests: `ModelLiveRunnerIT` asserts the label against the backend in use; passes on ROCm.

---

**Session 173** - Text encoders at vector speed on CPUs without fused multiply-add; the facade plays adapters as the CLI does

- Embedding models and rerankers computed their matmuls, attention and GELU with fused multiply-add on every CPU. On a
  CPU without the instruction (Intel before Haswell, AMD before Piledriver) the JVM computes it exactly in software,
  so embedding and reranking effectively stalled. There the encoders now multiply, then add, at the same vector width;
  results differ from an FMA CPU's in the last bits only, and FMA CPUs run the same code as before. The JVM's
  `UseFMA` flag decides once per process (chapter 13.7).
- Corrected: `JunoPlayer.Builder.loraPlayPath` did not mark the process as playing adapters the way `--lora-play`
  does, so on a GPU it loaded the training-time weights instead of the packed playback weights, and a call selecting
  the same adapter through `loraServe` answered differently. It now plays as `--lora-play` does.
- Tests: `EncoderGemmTest` (vector speed without hardware FMA); `JunoPlayerLoraServeLiveTest` passes on CUDA; the tests
  that build an adapter-playing player clear the process-wide marker afterwards.

---

**Session 172** - Every reranker family served: GTE, ModernBERT, JinaBERT v1 and MiniLM; 0.1.3 described in full

- Ten rerankers in six families on every reranker surface (`/v1/rerank`, the console, the Java facade, `./juno test`),
  each checked against an independent float64 implementation of the published model. New: gte-multilingual-reranker-base
  (`new`), gte-reranker-modernbert-base (`modern-bert`: local and global attention, byte-level BPE pairs, mean
  pooling), jina-reranker-v1-tiny-en and -turbo-en (`jina-bert-v2`: ALiBi, lower-case BPE pairs) and
  ms-marco-MiniLM-L6-v2 and -L12-v2 (WordPiece pairs with token types). All are in the model store.
- `--ggufRopeFix true|false` (default `true`; `juno.ggufRopeFix`, `JUNO_GGUF_ROPE_FIX`): the public
  gte-multilingual-reranker-base file states its rotary settings wrongly; Juno uses the published base and factor in
  memory and says so on the startup line; `false` refuses the file. Any other file declaring linear scaling without a
  factor is still refused.
- The public jina-reranker-v1 and ms-marco-MiniLM files lost the model's pooler: Juno reads it from the model's
  published `model.safetensors` saved beside the GGUF, after checking that file belongs to the same model; without it
  the load is refused, naming the path. Model store entries may carry such a `companion` file, downloaded, verified
  and deleted with the model and listed by `/v1/store/models` (API contracts updated).
- Release notes, README, book index (Part 14's three showcases in the table of contents) and the supported-formats
  table in chapter 1.4 describe the whole of 0.1.3: rerankers, per-request adapters, adapter profiles, `n` and
  `logit_bias`, the new quantization formats and `./juno quantize`, the cookbook showcases.
- `--encoderGelu tanh|exact` (default `tanh`; `juno.encoderGelu`, `JUNO_ENCODER_GELU`): the BERT encoders can compute the
  exact GELU their models were trained with instead of the tanh approximation, on the Vector API; the startup line
  names `exact` when it applies. Scores move by up to 0.4% of the score range on bge-reranker-base; order unchanged.
- Corrected: a rerank-only encoder architecture passed the model gate only in the node, so `./juno local` refused
  gte files as unknown; tensor shape checks treat trailing dimensions of 1 as equal; `juno-api.yaml` listed no
  `rerank` capability.
- Tests: `EncoderConfigTest` (the correction and its refusals), `EncoderWindowAttentionTest`, `PooledRerankHeadTest`
  (safetensors reader, companion refusals, ALiBi slopes), `BpePairTokenizerTest`, `LowercaseBpeTokenizerTest`,
  `WordPiecePairTest`, `BpePreTokenizerTest` (the `modern-bert` split), `EncoderGeluTest`, `ModelStoreTest` (companion files),
  `RerankParityLiveTest` (nine files, oracle parity and order).

---

**Session 171** - Qwen3-Reranker served as a reranker; leaner reranker load; groundwork for GTE rerankers

- Qwen3-Reranker (a decoder reranker: rank pooling, a yes/no head and a rerank template in the file) runs on every
  surface that serves rerankers: `/v1/rerank`, the console, the Java facade and `./juno test`; its score is the
  log-odds of "yes". Cluster, LoRA training and merge refuse it, naming the file as a reranker. Model store entry
  `qwen3-reranker-0.6b`.
- The decoder reranker loads without a language-model head and reads its token table from the file's bytes,
  about 450 MB less heap.
- Encoder rerankers of the GTE family (`new`) load with linear rotary scaling read from the file; a file that
  declares linear scaling without a factor is refused with the reason (the public conversions carry wrong rotary
  frequencies).
- Corrected: the over-context live check sizes its text from the file's context length; the refusal wording says
  "is a reranker" for both kinds.
- Tests: `TemplatePairTokenizerTest`, `DecoderRerankParityLiveTest` (against a float64 oracle),
  `JunoPlayerDecoderRerankLiveTest`, `Qwen3ScoreOnlyTest`.

---

**Session 170** - The ticket-triage showcase in the book; the docs preview needs no Python

- **Cookbook.** Chapter 14.7 describes the ticket-triage showcase: tickets routed to a team by embedding
  centroids, near-duplicates found, and a generative classifier that limits the answer to the label tokens with
  `logit_bias` and lets `n` seeded choices vote; the README and Part 14 list it with the other showcases.
- **Docs build.** `juno-documentation/build.sh` serves the local preview with the JDK's `jwebserver` (from `PATH`,
  `JAVA_HOME` or beside `java`) instead of a Python web server.
- **Corrected.** Chapter 8.1 no longer lists smoke scripts the test kit has removed; the kit's probes check long
  prompts, grammars, tools and the packed K-quant kernels. Two LoRA tests no longer fall back to a model path on
  one contributor's machine (they skip without `models/` as before).

---

**Session 169** - Adapter profiles and dataset reports; LoRA adapters picked per request; the LoRA REST API in the contracts; two cookbook showcases

- **Adapter profile and dataset report.** `./juno lora --profile-model <embedding model id or GGUF>` embeds the
  training examples (a Q&A pair's question, or a paragraph of raw text) before each training command and prints
  and writes `<adapter>.dataset-report.json`: near-duplicate pairs (`--profile-duplicates cosine:0.95` by default,
  or `top:K`), outliers below the set's 10th-percentile cosine to its centroid, and cluster sizes
  (`--profile-clusters groups:auto` by default, the set's 75th-percentile pairwise cosine as the threshold; or
  `groups:F`, `kmeans:K`). `/save` writes `<adapter>.profile.json` (encoder id, prefix, dimensions, example
  count, unit centroid, spread mean and p10); a later session merges into it; a profile from another embedding
  model is refused at startup, as is the flag outside `./juno lora` or with a reranker or chat model.
  `LoraTrainer.profileWith(...)`; `POST /v1/lora/train-file-qa` adds `datasetReport` counts, `/v1/lora/save`
  the `profile` path. Chapters 3.2, 3.5, 4.3, 4.6.
- **Adapters per request.** `--lora-serve name=path[:scale],...` (local, cluster; env `LORA_SERVE`,
  `JUNO_LORA_SERVE` for the standalone node and coordinator) loads adapters that each request picks with
  `x_juno_loras: [{"name", "scale"}]` (native `loras`). A request without it gets the base model plus any
  `--lora-play` adapters; one adapter at scale 1.0 computes exactly what `--lora-play` with that file computes.
  A session that changes its adapters starts from an empty KV cache. Cluster nodes receive the selection with
  every forward pass (`ForwardRequest.loras`). Refused with 400 naming the field: another shape, an unknown
  adapter, any selection on a server without `--lora-serve`; at startup: with `./juno lora`, with
  `--session-dir`, and for QA-LoRA or DoRA files. `JunoPlayer.Builder.loraServe`, `chat(messages, params,
  loras)`, `JunoHttpClient.withLoras`. Chapters 3.2, 3.4, 3.5, 4.4, 4.6, 4.7, 5.1 to 5.3, 6.2, 13.9; both API
  contracts and `inference.proto`.
- **LoRA REST API in the contracts.** `/v1/lora/train-file-qa` and `/v1/lora/save` (served by `./juno lora
  --api-port`) are in `openapi.yaml` and `juno-api.yaml`; chapter 5.1 lists them.
- **Cookbook adapter router.** Chapter 14.5 documents the new `adapter-router` showcase: each chat request goes
  to the adapter whose profile is nearest, to one process per adapter or to one `--lora-serve` process.
- **Cookbook private RAG.** Chapter 14.6 documents the new `private-rag` showcase: questions over a folder of
  documents in one JVM, with an embedding model, a reranker (its order fused with the retrieval order) and a
  chat model that cites the passages it answers from.
- **Corrected.** `./juno cluster --lora-play` without `--jfr` served the base model: the cluster REPL never
  handed the adapter to the nodes; every cluster path now does. Chapters 3.5 and 4.4 said several `--lora-play`
  adapters cost nothing per token; they are joined into one adapter of their summed rank whose low-rank term is
  computed at every token. The multi-pair example in chapter 4.6 called a method that does not exist.
- Tests: `LoraProfileTest`, `LoraProfilerLiveTest` (all-MiniLM-L6-v2: planted duplicate and outlier, merge,
  refusals, three-topic clusters), `LoraApiContractTest` (LoRA REST answers against both contracts),
  `LoraAdapterCatalogTest`, `LoraPerRequestHandlerTest` (a selection is bit-identical to `--lora-play`,
  interleaved requests do not mix), `LoraRequestPolicyTest`, `GenerationLoopLoraSelectionTest` (session KV kept
  or dropped), `LoraRequestRestTest`, `JunoHttpClientLorasTest`, `JunoPlayerLoraServeLiveTest` (TinyLlama).

---

**Session 168** - Rerankers served: `POST /v1/rerank`, `JunoPlayer.rerank`, the rerank console; long encoder inputs faster

- **Rerank endpoint.** `./juno local` on a reranker (bge-reranker-base, bge-reranker-v2-m3,
  jina-reranker-v2-base-multilingual) serves `POST /v1/rerank`: `query`, `documents` (strings or `{"text": ...}`),
  `top_n`, `return_documents`; results highest score first, equal scores in request order, `relevance_score` the
  model's raw logit, `usage` the tokens of every pair (`RerankHandler`, `RerankApiServer`). A query/document pair
  over the model's context answers 400 `context_length_exceeded` naming the document, its tokens and the limit;
  a blank query or document, no documents, `top_n` below 1 and the embedding fields answer 400 naming the field.
  On a reranker server chat and embeddings answer 400 `model_is_rerank_only` (`MODEL_IS_RERANK_ONLY` on the native
  routes); every other server answers `/v1/rerank` with 400 `model_is_not_reranker`. Chapter 5.6, both API specs.
- **Console, CLI and JVM facade.** A rerank console (`query || document || ...`) with its startup line;
  `./juno cluster`, `./juno lora`, `./juno merge`, `--lora-play`, `--mmproj-path`, `--schedule continuous` and
  `--prefill-batch` refuse a reranker in one `ERROR:` line naming it as a reranker; `--gpu-layers`, `--parallel` and
  `--pooling` print a notice. `JunoPlayer.rerank(query, documents)` and `startRerankApiServer(port)`; `chat()` and
  `embed()` on a reranker, and `rerank()` on any other model, throw naming the model. `./juno test` runs five
  reranker checks (`RerankLiveChecks`).
- **Model store.** Capability `rerank`; the three rerankers in Juno's list with pinned files and heaps 2g, 3g, 2g.
- **Long encoder inputs.** Inputs of 512 tokens and more attend through two float products per head with a
  softmax between, instead of one key at a time: a 4000-token pair on bge-reranker-v2-m3 several times faster,
  short inputs unchanged. Every row's result stays independent of the batch, the thread count and JIT
  compilation; the softmax exponential is built from exactly specified lane operations for that reason.
- **Corrected.** `./juno` ran the first `juno-player-*-shaded.jar` in `target/`, so after a version change it could
  silently run the previous version's build; it now runs the jar of the version in `pom.xml`, as `juno.bat` does.
  The embeddings chapter no longer says encoders run on the integer kernels.
- Tests: `RerankApiServerTest` (ordering, ties, `top_n`, every refusal by field, over-context, other routes, model
  list), `JunoPlayerRerankLiveTest` (ranking against the float64 reference, refusals, console line, server),
  `EncoderApiServerTest` and `EmbeddingsDisabledTest` (`/v1/rerank` refused), `EncoderSurfacesTest` (reranker
  wording), `ModelCatalogTest` (capability and list), `BidirectionalAttentionTest` (both attention paths against a
  double reference up to 700 rows, long and mixed segments, first call equal to later calls, exponential accuracy).

---

**Session 167** - Cross-encoder scoring and the Unigram tokenizer in the engine; exact, faster text encoders

- **Unigram tokenizer.** Vocabularies declared `tokenizer.ggml.model = t5` (the XLM-RoBERTa family) are read by
  `UnigramTokenizer`: the file's precompiled character map (`PrecompiledCharsmap`), whitespace handling as the
  file declares it, and best-path segmentation over the piece scores, with consecutive unknown code points merged
  into one unknown token. `PairTokenizer.encodePair` builds a cross-encoder's query/document input,
  `<s> q </s></s> d </s>`. `GgufTokenizer` refuses these vocabularies instead of reading them as SentencePiece BPE.
- **Cross-encoders.** A `bert` file with a classification head (`cls.output.weight`) loads as a reranker:
  `RerankEncoder.score(pairs)` returns one relevance logit per query/document pair (`RerankHead`: dense layer and
  tanh when present, then the output layer). Checked on bge-reranker-base, bge-reranker-v2-m3 and
  jina-reranker-v2-base-multilingual, whose fused Q/K/V weights and one-row token-type table the `bert` encoder
  now reads. `TextEncoders.load` refuses a reranker, which produces no embeddings. No endpoint serves rerankers
  yet.
- **Text encoders.** Encoders keep their weights as float (`EncoderWeight`) and multiply in float
  (`EncoderGemm`), with GELU, the SiLU gate and the post-norm steps spread over the CPU pool: embeddings are
  faster on the CPU, match a float64 reference implementation (cosine 1.000000 on nomic-embed-text, bge-small and
  all-MiniLM), and no longer depend on `-Djuno.cpu.integerKernels` or on the first call running before JIT
  compilation. The cost is memory: four bytes per weight (nomic-embed-text about 590 MB of heap, within the
  store's 1 GB). The token table is read one row at a time from the file's bytes (`EmbeddingRows`), so a
  250k-piece vocabulary is not expanded to float.
- **Version.** The release branch builds as 0.1.3 (every module, `juno-bom`).
- Tests: `UnigramTokenizerTest` (segmentation, unknown runs, both whitespace modes, user-defined pieces,
  invalid bytes, pair form, a hand-built character map), `UnigramTokenizerParityLiveTest` (token ids equal to a
  second engine's on 18 pairs per model, long pairs at the context limit included, and character-map texts),
  `GgufTokenizerUnigramRefusalTest`, `RerankEncoderTest` (head against a double-precision reference, fused and
  separate Q/K/V equal, batch equal to single, refusals), `RerankParityLiveTest` (scores within 0.001 of the
  score range of a float64 reference, document order equal to it and to a second engine), `EncoderGemmTest`
  (ragged shapes against a double reference; each row bit-identical alone, in any batch position, on one thread
  and before and after JIT compilation); `EncoderParityLiveTest` now holds every encoder to cosine 0.9999.

---

**Session 166** - Several choices (`n`) and token bias (`logit_bias`) on every generating surface

- **Token bias.** `logit_bias` on `/v1/chat/completions`, `sampling.logitBias` on `/v1/inference` and
  `logit_bias` on `/v1/vision/chat` are honoured instead of ignored: a value in -100..100 is added to the
  token's logit after any grammar mask, -100 bans the token, and a positive bias never lifts a token a grammar,
  `response_format` or tool call has masked (`LogitBias`, `LogitBiasStep`, `LogitBiasField`). An id at or above
  the model's vocabulary size, a value out of range or more entries than `--max-bias-entries` answers 400
  naming the field. Sampling runs where the generation loop runs, so a cluster applies it with no node change.
- **Several choices.** `n` from 1 to `--max-choices` on `/v1/chat/completions` returns `choices[i]`; each
  choice is an ordinary request (`ChoiceFanOut`), batched through `--parallel` on the static schedule and in the
  running set on the continuous one. With `seed` s, choice i equals a single request with seed s + i. Usage
  counts the prompt once and sums the completions; `response_format`, tools and `logit_bias` apply per choice.
  Streaming carries each chunk's choice index, in the `--choices-stream` order (`interleaved` or `sequential`),
  with one `[DONE]`. `n` above 1 with `x_juno_session_id`, and `n` other than 1 on `/v1/vision/chat`, answer 400.
- **Flags.** `--max-bias-entries` (default 300; 0 refuses any entry), `--max-choices` (default 16; 1 refuses `n`
  above 1) and `--choices-stream` on `local` and `cluster`, also as `JUNO_MAX_BIAS_ENTRIES`, `JUNO_MAX_CHOICES`
  and `JUNO_CHOICES_STREAM` (`SamplingFieldOptions`); an invalid value stops the launcher naming the flag.
- **JVM facade.** `JunoPlayer.chat(messages, params)` takes per-call sampling parameters and
  `choices(messages, n, params)` returns several answers; `Builder.maxBiasEntries`, `maxChoices` and
  `choicesStream`. A bias the sampler could not honour throws instead of being skipped.
- **Corrected.** `juno-player` tests now run with the `node` module's JVM flags, so the embedding encoder's
  live test passes when its model file is cached.
- **Contributing guide.** Creating a release branch now bumps the version in the same commit
  (`mvn versions:set`, and the test kit's parent version), with a check and the reason: a branch left at the
  previous version makes local installs overwrite that published release in the local Maven repository.
- Tests: `LogitBiasStepTest`, `SamplingParamsTest` (bias validation), `SamplingFieldOptionsTest`,
  `LogitBiasRequestFieldTest` and `LogitBiasHttpTest` (both REST surfaces, 400s), `ChoiceFanOutTest`,
  `OpenAiChatChoicesTest` (indexes, seed s + i, usage, both stream orders, `n = 1` equal to absent),
  `SamplingFieldsContinuousTest`, `SamplingFieldsPlayerTest` (launcher flags, facade checks, vision), and two new
  `ThreeNodeClusterIT` cases (a ban and two seeded choices over gRPC). Output without either field is
  byte-identical to the previous release on the CPU, and decode throughput is unchanged.

---

**Session 165** - `./juno quantize`; mapped weights by default; Q6_K block scales converted inline; every format named in the model listings; `./juno test` prompts in each model's own template

- **`./juno quantize`.** Writes a quantized copy of an F32, F16 or BF16 GGUF in one of ten formats Juno reads back:
  Q8_0, Q6_K, Q5_1, Q5_K, Q5_0, Q4_1, Q4_K, Q4_0, Q3_K, Q2_K. The output projection takes Q6_K when the target has
  fewer bits; Q2_K keeps the attention value and output and the feed-forward matrices in Q3_K, as published Q2_K
  files do; a row that is not a multiple of 256 weights takes a 32-weight format of the next precision up. IQ
  targets, already quantized sources, unsupported architectures and an output that is the model file are refused
  before anything is written, and the output appears under its name only when complete. Rows are encoded in
  parallel from a read-only mapping, so the default heap serves any model size.
- **`--mmap-weights auto` is `on`.** Mapped weights were measured as fast as weights read into memory, on the CPU
  and the GPU (generation, prefill, allocation per token, GC pauses), and they load in seconds. `off` reads every
  tensor into memory as before, which counts against the JVM's direct-memory limit.
- **CPU generation on Q6_K weights.** Nearly every Q6_K block scale in real models is an FP16 subnormal, and its
  conversion was a call out of the kernels' block loops that slowed CPU generation on every model with Q6_K
  tensors. Subnormals are now converted inline; the values are bit for bit the same.
- **Corrected: the format the model listings name.** `/v1/models` (`x_juno_quantization`) and the native model
  listing named an IQ4_XS model BF16 (file type 30 was read as BF16, which is file type 32), and Q4_1, Q5_0, Q5_1,
  the other IQ formats and the Q5_K_S mix Q4_K_M. Every format Juno reads now has its own name; a mix of block types
  is named by the type most of its matrices use. The API contract lists the names.
- **Corrected: `./juno test` prompts.** Every check formatted its prompts in one generic chat format whatever the
  model, which a 2-bit model answered with an empty reply about half the time. Each model is now prompted in its own
  chat template, chosen as `./juno local` chooses it, and the first check samples with a fixed seed.
- **Docs.** Chapters 3.1 (`quantize`), 3.2 (its flags; `--mmap-weights auto` is `on`), 1.4 (quantizing; heap
  sizing with mapped weights), 3.7 (the prompts of `./juno test`), 8.3 (the kit's quantize probe), and the README.
- **Tests.** `GgufQuantizerTest` (every target format within its error bound on synthetic weights, the tensor rules,
  the refusals, metadata copied), `GgufKQuantEncoderTest` (the searched K-quant scales against plain rounding),
  `LlamaConfigQuantizationTest` (file types to formats, every quantize target read back as its format, the file-name
  fallback), `GgufReaderMappedTest` (`auto` maps).

---

**Session 164** - IQ4_NL weights stay packed on CUDA; a microbenchmark times every packed type against Q4_K

- **Packed IQ4_NL.** `--mmq auto` keeps IQ4_NL weights packed on the device as it does Q2_K to Q6_K, Q8_0 and Q4_0:
  the decode GEMV, the rows GEMV for batches up to eight and the tiled prefill GEMM, when a row is a multiple of 256
  weights (they were expanded to FP16 at upload). Each 4-bit code is looked up in the format's 16 values in
  registers, then multiplied as Q8_0 is. The same rule decides for the Llama output projection, Phi-3's fused
  projections and LoRA playback. The CUDA sources and their PTX are regenerated; the existing kernels' arithmetic
  is unchanged.
- **Microbenchmark.** `PackedMmqMicrobench` (in `node`, run from the shaded jar) times every packed type against
  Q4_K on the same shapes, for decode, the decode batch and the prefill GEMM, in rounds whose order rotates; with
  `--route-widths` it compares the tiled GEMM with dequantizing to FP16, window width by width. It replaces
  `PackedMmqTypesMicrobenchTest`.
- **Corrected.** The `--mmq` help of the console and the launcher, the LoRA playback notice and the handlers' log
  lines named Q4_K as the only packed type; they now name the packed types.
- **Docs.** Chapters 1.4 (IQ4_NL packed on CUDA), 2.4 (the packed types, the table lookup, the 256-weight rule),
  3.2 and 13.6 (`--mmq`).
- **Tests.** `PackedIq4NlParityTest` (CUDA: against the CPU IQ4_NL decoder at batch widths 1 to 512, rows bit for
  bit the lone GEMV, a decode batch wider than eight, activations the 8-bit copy holds exactly giving the exact
  product, the dequant-to-FP16 route); `PackedMmqMicrobenchTest` (both output formats); `MmqLayoutTest` and
  `Q4KResidentUploadTest` (IQ4_NL packed, IQ4_XS not).

---

**Session 163** - More GGUF weight formats: Q4_0 to Q5_1 and the IQ family run on the CPU and the GPU; Q2_K, Q3_K, Q8_0 and Q4_0 stay packed on CUDA

- **Block formats.** Q4_1, Q5_0 and Q5_1 load (they were refused at load), and Q4_0 runs (it loaded and failed at
  its first matmul). On the CPU they take the float-activation kernels (`GgufLegacyQuantCodec`: decode and matVec
  on the weight segments); on CUDA, Q4_1, Q5_0 and Q5_1 are expanded to FP16 at upload.
- **IQ formats.** IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS (GGML types 16 to 23
  and 29) decode bit for bit as the format defines them (`GgufIqQuantCodec`, tables in `GgufIqGrids`): CPU
  float-activation kernels, FP16 upload on CUDA. A model mixing them with K-quant tensors loads as a whole.
- **Packed CUDA weights.** `--mmq auto` keeps Q2_K, Q3_K, Q8_0 and Q4_0 packed on the device as it did Q4_K to
  Q6_K: the decode GEMV, the rows GEMV for batches up to eight and the tiled prefill GEMM (Q8_0 and Q4_0 when a row
  is a multiple of 256 weights). The same rule decides for the Llama output projection, Phi-3's fused projections
  and LoRA resident weights. The CUDA sources and their PTX are regenerated; the existing kernels' arithmetic is
  unchanged.
- **LoRA training.** The backward pass's transposed product over Q4_0 to Q5_1 and the IQ types decodes each weight
  row once and spreads it over the threads; it ran one full product per column before, too slow to finish a pass
  on a 1B model. An adapter trained on an IQ4_XS model, on the CPU and on the GPU with the same losses, plays
  back on both.
- **`gguf-info` and JFR.** `gguf-info` and `WeightDequantEvent` name the new types; a type Juno cannot decode
  prints as `UNKNOWN (unsupported by this reader)` with its type number.
- **Third-party material.** The IQ lookup tables are copied under the MIT license. Its notice is in the header of
  `GgufIqGrids` and, in every jar that holds the class, in `META-INF/THIRD-PARTY-NOTICES.txt`; `Legal.md` and
  chapter 9.1 list it.
- **Docs.** Chapters 1.4 (the formats on the CPU and the GPU), 2.4 (packed weights and the 256-weight rule, FP16
  for the rest), 3.2 (`--mmq`), 3.9 (`UNKNOWN` types in `gguf-info`), 8.3 (the kit's suites and model list), 9.1,
  13.6 and 13.7.
- **Tests.** `GgufReaderTest`: per new format a hand-computed block checked element by element (for the IQ types
  the grid lookup, sign pattern and scale nibble) and random blocks against an independent reference
  (`GgufIqReference`); `GgufIqGridsTest` (SHA-256 of the tables, the sign rule); `GgufLegacyQuantCodecTest` and
  `GgufIqQuantCodecTest` (matVec is the dot of the decoded rows bit for bit, upload dequantize, row-copy chunks,
  shapes refused, the training transpose); `MappedWeightKernelParityTest` (the new types on native segments equal
  the heap); `MmqLayoutTest`, `Q4KResidentUploadTest`; `PackedMmqTypesParityTest` (CUDA: the four packed types at
  batch widths 1 to 512 against the CPU dequantize), `PackedMmqTypesMicrobenchTest` (device timings, a reading);
  `ModelLiveRunnerIT` "Every tensor decodes" on each model it is given (`GgufTensorDecodeCheck`).

---

**Session 162** - Mapped weight loading: `--mmap-weights` maps the model file and reads the weights in place

- **Mapped weights.** `--mmap-weights auto|on|off` (env `JUNO_MMAP_WEIGHTS`, `-Djuno.mmapWeights` for an
  embedding application) on `local`, `cluster` and `lora`; cluster nodes take the launcher's value. `on` maps the
  model file's tensor data read-only: loading takes seconds instead of reading every tensor, the Java heap holds
  no weights, and processes on one file share its pages in the operating system's file cache; the first request
  reads from disk whatever is not cached yet. `off` reads every tensor into native memory at startup, which
  counts against the JVM's direct-memory limit (equal to `-Xmx` unless set) rather than the heap. `auto` is
  `off`. A startup line names the mode; any other value is refused.
- **Weights as read-only memory segments.** `GgufReader.QuantizedTensor` holds its bytes in a read-only
  `MemorySegment` in both modes (`WeightBytes`: unaligned little-endian reads, block headers in wide loads, a
  per-thread row copy for scalar loops). Every CPU kernel reads from it: integer decode, decode batch and
  prefill GEMM at both lane widths, the float-activation and dequantize paths, and the frozen forward of LoRA
  training. GPU uploads, `merge` and DoRA initialisation copy out at load. Greedy output is the same as before
  in both modes, on the CPU and the GPU; `./juno merge` writes byte-identical files.
- **Kernels.** The Q8_0 integer decode row is a vector dot per block (it was a scalar loop). The prefill GEMM
  unpacks each format in its own method, so the JIT keeps every widening inline once a JVM has run several
  formats. `GgufReader.f16ToF32` converts normal values inline and leaves the rest to a separate method.
- **Corrected.** Reading a model into memory took one unchecked `read` per tensor through an extra buffer, so a
  short read could go unnoticed; it now reads each tensor in one pass and fails on a short file.
- **Docs.** Chapters 1.4 (heap sizing), 3.2 (`--mmap-weights`, `juno.mmapWeights`) and 8.3 (the `quick` and
  `cpu` suites); 7.2 and 8.1 name the test kit's new script folders (`scripts/gate/`, `scripts/bench/`) and the
  kit probes that replace the smoke scripts. Launcher help in `run.sh` and `run.bat`.
- **Tests.** `GgufReaderMappedTest` (mapped and copied bytes equal the file for F32, F16, Q4_0, Q8_0 and Q2_K
  to Q6_K; mapped weights valid after `close()`; read-only; a model at an unaligned offset inside a container;
  the flag's values), `MappedWeightKernelParityTest` (in its own JVM: every integer and float kernel bit for bit
  equal on a read-only native segment and on the heap), `WeightBytesTest` (packed scale reads against the
  per-byte readers), and `GgufReaderTest` (`f16ToF32` on all 65536 bit patterns).

---

**Session 161** - Dedicated embedding models on the CPU: bge-small, all-MiniLM and nomic-embed-text

- **Embedding models.** `general.architecture` `bert` and `nomic-bert` load as text encoders
  (`TextEncoders`, `BertEncoderHandler`, `NomicBertEncoderHandler`): one pass over the whole input with
  bidirectional attention, no KV cache, the file's own pooling (mean or CLS). `WordPieceTokenizer` reads
  `tokenizer.ggml.model = bert` vocabularies; `GgufTokenizer` now refuses them instead of reading them as
  SentencePiece. A file is refused at load, naming the key or tensor, when it is causal, declares another
  pooling type, misses a tensor or has a shape that does not match its config.
- **Serving.** `./juno local` on an embedding model serves `POST /v1/embeddings` without `--embeddings` and
  runs an embed console (token count, dimensions, first values per line). The inputs of one request are
  encoded together (`-Djuno.encoder.batchRows`, default 512), each with the vector it gets alone. An input
  over the model's context answers 400 `context_length_exceeded`; it is never truncated. Chat completions
  answer 400 `model_is_embedding_only` and `/v1/inference` 400 `MODEL_IS_EMBEDDING_ONLY`.
- **Unit-length vectors.** Every `/v1/embeddings` vector is now unit length by default, chat models included
  (earlier releases returned the raw pooled vector); `x_juno_normalize: false` returns the raw vector.
  `dimensions` truncates with the published recipe where the model lists sizes (nomic-embed-text v1.5: 768,
  512, 256, 128, 64) and answers 400 otherwise.
- **Surfaces.** Cluster, `lora`, `merge`, the standalone coordinator, `--lora-play`, `--mmproj-path`,
  `--schedule continuous` and `--prefill-batch` refuse an embedding model in one `ERROR:` line with exit
  status 1; `--gpu-layers`, `--parallel` and `--pooling` print a notice. `JunoPlayer` gains `embed(String)`,
  `isEmbeddingModel()` and `startEmbeddingApiServer(int)`; on an embedding model `chat()` and the other
  generation methods throw, naming the model. `./juno test` runs six encoder checks on such a file.
- **Model store.** Entries carry a `capability` (`chat`, `vision`, `embedding`); embedding entries add their
  pooling, `dimensions` sizes and query/document prefixes. Juno's list adds `nomic-embed-text-v1.5`,
  `bge-small-en-v1.5` and `all-minilm-l6-v2`, pinned; `/v1/store/models` shows the new fields. API contract:
  `dimensions`, `x_juno_normalize`, the new error codes, `x_juno_*` model fields and the store fields in
  `openapi.yaml` and `juno-api.yaml`.
- **Docs.** Chapter 5.5 rewritten; 1.3, 1.4, 2.3, 3.1, 3.2, 3.7, 3.11, 5.3, 8.3 and 13.9 updated.
- **Tests.** `WordPieceTokenizerTest`, `WordPieceTokenizerParityLiveTest` (token ids against a second engine on
  all three files), `GgufTokenizerWordPieceRefusalTest`, `EncoderConfigTest`, `BidirectionalAttentionTest`
  (double-precision oracle, segments), `BertEncoderHandlerTest` and `NomicBertEncoderHandlerTest` (synthetic
  files against double references; batch equals single), `EncoderParityLiveTest` (vectors against a float64
  oracle and a second engine on the real files), `EmbeddingVectorsTest`, `EncoderApiServerTest`,
  `EncoderSurfacesTest`, `JunoPlayerEncoderLiveTest`, and new cases in `ModelFileGateTest`,
  `EmbeddingsHandlerTest`, `ModelCatalogTest` and `ModelStoreRoutesTest`.

---

**Session 160** - Hardware validation kit: other programs recorded by the resources they used, never by name

- **Other load.** While each probe runs, the kit samples what other programs use: their share of the CPU, the
  GPU's utilization while the probe holds no device memory, the device memory the probe does not hold, and the
  RAM in use that neither the kit nor the probe holds (Linux only; no GPU memory reading on Windows, where the
  driver reports none per process). `report.html` gives the amounts for each probe; `SUMMARY.txt` and
  `report.html` add an "Other load" line under Host for the run, and each warning that another program used
  the GPU carries the GPU amounts. Chapter 8.3 describes the sampling.
- **Corrected.** The kit kept the full command line of other GPU processes and wrote it into probe notes,
  `report.html` and the checkpoint. It now records amounts only, never a process ID, name or command line;
  notes in checkpoints written before lose the list when read, so `resume` and `ingest` do not carry it on. A
  reading kept noisy by a busy GPU names that cause once, in the progress line and in the attention list.
- **Tests.** In `juno-test-kit`: `OtherLoadTest` (wording, median, the run line), `HostMemoryTest` (RAM in use
  and a process's own share from `/proc`), `ProbeOutcomeTest` (an old note's process list removed, an old
  checkpoint read without the new fields), and new cases in `GpuLoadTest` (a count only, no name; Windows
  without per-process memory; the device query), `RunReportTest` and `ProgressLinesTest`.

---

**Session 159** - Model store: Juno's pinned models from Java and over REST, one model directory

- **Model store.** New package `cab.ml.juno.player.models`: a list of supported models, each one file in a model
  repository pinned to a commit, a size and a SHA-256 (`ModelCatalog`, `SupportedModel`, `ModelRepository`), and
  `ModelStore`, which finds a model in the model directory, verifies it and downloads it when it is missing or its
  hash differs (`ensure`, `ensureDefault`, `present`, `verified`, `remove`). Juno's own list (`models.json`) holds
  TinyLlama 1.1B Chat Q4_K_M, the default, and moondream2 Q5_K. The directory's `verified.json` records every
  hashed file, so a file is hashed once. The hardware validation kit and the cookbook use this package instead of
  copies of their own.
- **REST.** `GET /v1/store/models`, `GET /v1/store/models/{id}`, `POST /v1/store/models/{id}/download` (202, a
  verified download in the background) and `DELETE /v1/store/models/{id}`, on every API server: local and cluster
  `--api-port`, the coordinator and `JunoPlayer.startApiServer`. A model's state is `absent`, `present`,
  `verified`, `downloading` or `failed`; an id outside the list answers 404. Both API specifications describe them.
- **Model directory.** `~/.cache/juno/models` for every list; `-Djuno.models.dir` or `JUNO_MODELS_DIR` names
  another, and moves `--hf` downloads with it. Files the kit or the cookbook downloaded before are in
  `~/.cache/juno/models/kit`: move them up one folder to reuse them.
- **Docs.** Chapter 3.11, Model Store (it replaces chapter 14.5); the variables and properties tables, the
  native API and specification chapters, the module map, the kit chapter and Part 14 follow.
- Tests: `ModelCatalogTest` (Juno's list, pins, refusals), `ModelStoreTest` (verified reuse, replacement of a bad
  copy, refused download, read-only directories, remove, the directory setting, `verified.json` merging),
  `ModelStoreRoutesTest` (list, download to verified, a failed download, delete, 404 on every route).

**Session 158** - Cookbook part of the documentation; kit model list and evidence location

- **Cookbook.** The documentation has a Part 14, Cookbook: an overview (`part14/01-cookbook.md`) and one chapter
  each for the `juno-cookbook` modules, in-process chat (`local-chat`), LoRA tuning (`lora-tuner`), a Spring Boot
  proxy (`spring-proxy`) and the shared model store (`model-store`). The front page, the README and the JVM
  embedding quickstart link it; the quickstart's `LocalChat` link follows the module layout.
- **Hardware validation kit.** Chapter 8.3 describes the kit's supported models: one file each in a model
  repository (the Hugging Face Hub by default), pinned to a commit, a size and a SHA-256, with TinyLlama 1.1B Chat
  Q4_K_M as the default; `./juno-kit.sh --list` shows them, and the download directory with its `verified.json`
  is shared with the cookbook's model store.
- **Benchmark evidence.** The published runs are under `perf-compare/` at the top of the `juno-test-kit`
  repository (formerly `docs/perf-compare/`); chapters 7.2 and 7.3 say so.

**Session 157** - Day and night theme for the web pages; 256-bit kernel checks in a child JVM

- **Web pages.** The web console (`/`), the coordinator health dashboard (`/health-ui`) and the standalone
  health monitor page use the ml.cab Matcha palette, the same colours as ml.cab and the documentation, in a light
  and a dark variant. They follow the system preference; a day/night button in the header switches between the two,
  and the browser remembers the choice. Status badges and circuit states are tinted from the palette in both
  variants; numbers and node ids are set in IBM Plex Mono.
- **Documentation icon.** `juno-documentation/build.sh` copies the Juno `favicon.ico` into the built book after
  every build, since the book theme always links its own default icon.
- **Tests, corrected.** The 256-bit CPU integer kernel checks ran in the shared test JVM, where they could make
  the 128-bit prefill matmul of later tests box its vectors, so the allocation check `CpuKernelVectorEscapeTest`
  failed in some full `node` runs depending on JIT timing. A server runs one integer lane width for its whole life;
  the tests now do too. `CpuIntegerDecodeBatchTest` runs its 256-bit rows in a child JVM
  (`CpuIntegerDecodeBatchWideMain`), and `CpuIntegerWidthParityTest` runs the width parity checks
  (`CpuIntegerWidthParityChecks`) in a child JVM through `ChildJvmChecks`, which runs a checks class's `@Test` and
  `@CsvSource` cases outside JUnit.

**Session 156** - Juno logo, ml.cab colours for the documentation, Juno page icons

- **Logo.** The README opens with the Juno mark (four tiles, J U N O), with light and dark variants in
  `assets/`; the front page of the documentation shows it too.
- **Documentation theme.** The book uses the ml.cab Matcha palette in light and dark mode, the ml.cab logo in
  the top bar and IBM Plex Mono in code blocks, through `mlcab-theme.css` loaded from `myst.yml`; layout and
  type sizes are unchanged. The browser icon of the book is the Juno mark.
- **Page icons.** `health` and `coordinator` carry the Juno icon set under `src/main/resources/static/`
  (SVG, ICO, 32 and 180 px PNG, with `ICONS.md` giving the head links). The web console (`/`), the
  coordinator health dashboard (`/health-ui`) and the standalone health monitor page link it as their browser
  icon and show the Juno mark in their header, replacing the generic chart glyph on the health pages. Both
  servers answer `GET /juno-icon.svg`, `/juno-icon-32.png`, `/juno-icon-180.png` and `/favicon.ico` from the
  classpath (`PageIcons`, read once at startup). The archived performance report
  `assets/juno_test_matrix.html` shows the Juno icon.
- **Tests.** No new test classes; `InferenceApiServerTest` and `SessionRoutesTest` start the server with the
  icon routes registered and pass.

**Session 155** - Tensor parallelism described as it is, a startup warning for it; Maven 3.8; `--hf` first in the README

- **Tensor parallelism, corrected.** The documentation, the launcher help and the code comments described
  `--pType tensor` as giving each node a slice of the attention heads and FFN width. No handler reads the rank it
  is given: every node loads and runs the whole model and the coordinator sums the N complete logit vectors, so the
  mode costs N times one node's memory and compute and gives no speedup; the greedy token is unchanged and sampling
  above temperature 0 is sharper than on one node. Chapters 2.1, 2.2, 3.1 and 3.4 now say so, 13.9 Known Limitations
  gains a Clusters section (also stating that a lost node fails the request and membership is fixed at launch), and
  the 0.1.0 release notes carry a correction. The `run.sh` / `run.bat` help gave the constraint as
  `numHeads % 3 == 0`; the shard planner requires an even head count, and the help now says that.
- **Startup warning.** Every tensor-parallel launch states the above: the console prints it on both cluster launch
  paths and `juno-master` logs it (`TensorParallelNotice`). Pipeline launches print nothing new.
- **Fault tolerance, corrected.** The EU AI Act chapter credited `FaultTolerantPipeline` and the circuit breaker with
  handling node failure. They are built and unit-tested but not wired into production; the chapter now says so and
  rates operational robustness Partial instead of Strong.
- **Maven 3.8.** Building from source needs Maven 3.8 or later; it was stated as 3.9, which the build never needed
  (every build plugin requires 3.6.3 or later, and the full build and tests pass on 3.8.7). The README, chapters
  1.1, 8.1 and 8.3, the 0.1.2 release notes and the hardware validation kit's launchers and messages say 3.8 now.
- **README.** `--hf` is the first way to get a model in every console example (local, Windows, REST, LoRA,
  playback, and a new `./juno cluster` example); `--model-path` is the alternative for a local file. Every
  documentation link points at the published book (`https://ml.cab/juno-documentation/<page>/`); the relative link to
  Part 12 is replaced, the vision chapter, Architecture and the hardware validation kit are listed, and the link to an
  outdated performance page is removed.
- **Workspace checkout.** `juno-test-kit/workspace-checkout.sh [BRANCH]` brings each workspace repository to one
  branch: it clones a missing repository, fetches, checks out `BRANCH` (created locally from the default branch
  where the remote has none, not pushed) and fast-forwards it; without `BRANCH`, each repository goes to its
  remote's default branch. A repository with uncommitted changes in the way or a diverged branch is reported and
  left as it is, and the script exits 1.
- **Tests.** A real 3-node TinyLlama cluster prints the warning under `--pType tensor` and not under
  `--pType pipeline`; `registry` and `juno-player` unit tests (164, 0 failures) and `mvn verify -pl juno-master`
  (20 integration tests, 0 failures) pass; the checkout script was run against local repositories for a fresh
  clone, a branch missing on one remote, a remote that moved ahead, uncommitted changes, a diverged branch, and a
  rerun.

**Session 154** - Vision requests see the whole image again under windowed prefill

- **Fixed.** Since batched prefill began running long prompts in `--prefill-batch` windows (32 tokens by default),
  the vision handler numbered image patches from 0 in every window, so every window that held image positions
  received the image's first patches again: moondream2 saw only the top-left strip of a photo and described that
  (a man biting an apple against a blue backdrop came back as "a blue background"). Patch numbering now continues
  across a request's windows, giving each image position the patch it receives in a single window, on both
  schedules. A window that does not start where an earlier window of the same request ended fails the request
  rather than splice patches it cannot place. `--prefill single`, and a `--prefill-batch` at least as long as the
  prompt, were never affected; the CPU's vector width played no part.
- **Tests.** A vision unit test checks that 32-, 7- and 1-token windows splice exactly the activations of one window
  over the whole prompt; it fails against the previous numbering. The hardware validation kit gains
  `vision.content.moondream2` (in the `cpu` and `all` suites): a fixed photo of a family at a kitchen counter,
  captioned at `--prefill-batch` 32 and 1024, must be described as showing a child and fruit; with the previous
  numbering the 32-token run described only the shelves behind them. The existing vision probe prefills one token
  at a time and could not see this.

**Session 153** - A twelfth live check, prompts shared across requests; corrected docs

- **Checks.** `./juno test` and the real-model integration test run a twelfth check, prompts shared across requests:
  on one loaded model, per schedule, a request alone and then two that open with the same system prompt submitted
  together, with shared prompts off and then on. Both later requests must start from the first one's kept prompt, and
  every reply must equal the reply computed with sharing off, token for token. On CUDA the check prefills one position
  at a time, so that it compares the sharing and not the window split. It runs in process in every `-DpType` mode.
- **Corrected.** `docs/howto.md` listed a `q8_0` or `q4_0` host KV beside GPU attention as never shared. Since GPU
  attention stores its copy in the host's type, such a KV is shared; only a model whose GPU copy stays FP16 (a head
  width that is not a multiple of 32) is refused, and the startup refusal now says so. The README's KV section now
  covers shared prompts and idle page reclaim. With the device-resident decode region, TinyLlama's reply to the
  residency smoke prompt matches the op-at-a-time path for 31 tokens, not 32 as documented: attention's decode block
  sums in a new order, and the region's norms already summed in a different order from the CPU's.
- **Smoke.** `smoke-gpu-residency.sh` fails a TinyLlama difference between residency on and off only within the first
  24 generated tokens (`--hard-n-gen`, one more request per mode), and still reports the 32-token comparison with the
  first word where the replies part.
- **Speed.** The KV cache work since `e16748ad` (in-place paged reads, shared prompts, idle page reclaim, `q4_0`,
  quantized GPU KV, `f16` halves, saved sessions), measured against that build on the four test models, median of three,
  CPU clocks pinned, both builds at the same loaded GPU clock: on CUDA prefill 1.01x to 1.07x, decode 1.02x to 1.09x,
  allocation per token 0.71x to 0.97x; on the CPU prefill 0.99x to 1.02x, decode 1.00x to 1.01x, allocation per token
  0.97x to 1.02x; no GC pause while generating.

**Session 152** - Sessions saved to disk and restored in a later process, over REST

- **Endpoints.** `POST /v1/sessions/{id}/save` writes a session's KV (the session `x_juno_session_id` names) under the
  directory the server is started with, `--session-dir PATH` (`JUNO_SESSION_DIR`); `POST /v1/sessions/{id}/restore`
  reads it back, in the same process or a later one; `DELETE /v1/sessions/{id}` frees the session's KV in memory (the
  endpoint the API had promised). Each answers the session id, its token count, the bytes written or read and the time
  taken. Without `--session-dir`, save and restore answer 400 naming the flag. The client never sends a path; the id is
  1 to 128 letters, digits, `-`, `_` or `.`. Nothing touches the disk except these calls.
- **What is saved.** One file per stage holding that stage's layers' rows exactly as the host KV stores them (halves
  for `f16`, floats for `f32`, blocks for `q8_0` and `q4_0`), with a checksum, and a manifest. Files are written to a
  temporary name and renamed into place. Rows are stored by position, so a session saved under one schedule restores
  under the other. After a restore the next turn sends the whole conversation as usual and only its new tokens are
  prefilled; on TinyLlama its reply equals the uninterrupted session's, token for token, on the CPU and on CUDA (where
  the restored rows are copied into GPU attention's device KV), at `f16` and `q8_0`, across a new JVM, a killed and
  restarted server, and a restarted cluster.
- **Refusals.** A restore checks the manifest before it changes anything: the model file (name, size and a SHA-256 of
  its first MiB), the `--lora-play` adapters, the cache types and the format version; each stage then checks its layer
  range, KV width, tokens and checksum. Any difference answers 400 naming it, a missing session 404, and a session with
  a request in flight 409 (a chat request for a session being saved, restored or deleted answers 409 too). A session
  whose KV holds an image is not saved.
- **Cluster.** Each node saves its own layers under its own session directory (new node calls beside the forward pass)
  and the coordinator keeps the manifest, so a saved session restores on the same nodes, or anywhere the directories
  are shared; the launcher passes the directory to the node processes. Deleting a session now frees its KV on the
  nodes too, which ending a session did not.
- **Embedding.** `JunoPlayer.builder(model).sessionDir(dir)` and `player.sessions()` reach the same store in process;
  `JunoHttpClient.withSession(id)` sends the session id, and `saveSession`, `restoreSession` and `deleteSession` call the
  endpoints. The interactive prompt has no save command.
- **Fixed.** With `--lora-play` on a Qwen2 model, a request's KV was never freed: the Qwen2 LoRA handler did not pass
  `evict` (or the KV length hint) to the handler that holds the KV.
- **Corrected.** Session 141 said a reply that starts from a kept prompt is unchanged on CUDA. It is unchanged on the
  CPU; on a GPU it can differ, because a GPU prefill window of more than eight positions runs a different kernel from a
  narrower one and a kept prompt moves the windows (on TinyLlama one reply in the smoke test changes after about a
  dozen tokens). With `--prefill-batch 1` it is unchanged on a GPU too, and the smoke test's GPU run compares sharing
  that way.
- **Checks.** `./juno test` and the real-model integration test run an eleventh check, a session saved on a cluster and
  restored after the cluster restarts, pipeline and tensor parallel. New `scripts/performance-tests/smoke-kv-cache.sh`
  drives shared prompts, page reclaim and a save, kill and restore over REST. Hardware validation kit:
  `session.save-restore.<model>` (CPU) and `gpu.session.save-restore.<model>` (CUDA) save in one JVM and restore in a
  new one.

**Session 151** - The host KV cache stores real half floats and grows only to the request's length

- **`f16` stores IEEE halves.** `--cache-type-k/-v f16`, the default, now stores each key and value as a half float,
  2 bytes, on the dense and the paged host KV alike (it stored 4-byte floats under that name). The float32 rows stay
  available as `f32`, whose spellings `f32`, `fp32` and `float` already parsed. CPU attention decodes a head's slice of
  a half row as it reads it, as it does for `q8_0` and `q4_0`; nothing is copied out. On a GPU launch, GPU attention's
  device copy already held FP16 rows; they are now the host rows byte for byte, so a prefill window's host KV takes the
  device's rows as they are, half the bytes over the bus and no float copy. Under `f32` the device copy stays FP16, and
  the launch says so at startup.
- **Growth toward the request's length.** The server tells every stage how many positions a request can write (its
  prompt plus `max_tokens`, plus the speculative lookahead), once per request before its prefill; cluster nodes get it
  with the request's next forward pass (a new optional field of the gRPC forward request). A dense host KV still
  doubles from 64 positions, but never past that count, so a 2,048-token prompt with 64 more tokens allocates 2,112
  positions where it allocated 4,096, and a short reply under a large `max_tokens` allocates no more than before. The
  continuous schedule's paged KV, which grows a page at a time, is unchanged.
- **Footprint.** On Phi-3.5-mini (CUDA, 2,048 prompt tokens and 64 generated) the request's host KV is 0.83 GB against
  3.2 GB (0.258x), and the live heap with the request held is 4,543 MiB against 7,103 MiB (0.640x), so a 2,048-token
  request fits a 6 GiB heap where it needed 8 GiB. Half floats alone would leave 5,567 MiB.
- **Quality.** Against `f32` host KV on TinyLlama, Qwen2.5-3B, Phi-3.5-mini and Mistral 7B (CPU attention, a fixed
  2,048-token text): mean NLL 0.99967x to 1.00053x, and greedy agreement over 512 generated tokens 99.02% to 99.80%.
- **Speed.** Against the previous build, clocks not pinned (TinyLlama and Phi-3.5-mini, CPU and CUDA): prefill 0.97x to
  1.12x and decode 0.98x to 1.00x. GPU prefill gains most (1.12x at 512 tokens on Phi-3.5-mini), from the host KV taking
  the device's rows as they are; CPU prefill at 2,048 tokens reads 0.97x, the cost of decoding half rows in CPU
  attention. The previous build ran out of heap on a 2,048-token prompt in the comparison's 6 GiB heap. Allocation per
  token in the handler is unchanged. The first request in a process to read `f16` rows runs that code before it is
  compiled (about 0.1 s once; a `--lora-play` reply after training shows it).
- **Hardware validation kit.** `gpu.kv-footprint.<model>` reads the host KV and the live heap of that request on each
  sweep model, and fails if the KV grew past the request's positions.

**Session 150** - GPU decode: the FFN gate and up projections run as one launch

- **One launch for two projections.** In the GPU decode region, a layer's FFN gate and up projections now run as one
  kernel launch where both are Q4_K matrices of the same shape (every Q4_K_M model tested): each thread reads its slice
  of the quantized input once for both matrices, and where a row has at most 8 super-blocks (hidden width up to 2,048)
  the warps one row leaves idle compute the next row. Other weight types keep two launches.
- **Kernel time.** On each tested model's gate and up shape, the launch takes 0.63x to 0.94x (TinyLlama), 0.75x to 0.88x
  (Qwen2.5-3B), 0.88x to 0.97x (Phi-3.5-mini) and 0.94x to 0.97x (Mistral 7B) of the two launches' time, wherever the
  input lands in device memory.
- **Decode speed.** At a 2,048-token context, clocks pinned, with `f16` / `q8_0` GPU KV: TinyLlama 1.075x / 1.027x,
  Qwen2.5-3B 1.016x / 1.045x, Phi-3.5-mini 1.029x / 1.015x and Mistral 7B 1.014x / 1.019x the previous build's decode
  rate, faster in every measured cycle on every model. `q8_0` decode stays at or above 0.95x the `f16` rate.
- **Outputs.** Every row is the single-matrix kernel's arithmetic with the same roundings, so outputs are unchanged bit
  for bit. Prefill, batched decode, the CPU path and LoRA are unchanged.

**Session 149** - FP16 decode on the GPU is faster at long context: decode attention runs a wider block

- **Decode attention on 256 threads.** With GPU attention and the default `f16` KV, a decoded token's attention now runs
  on 256-thread blocks (64 slots), where it ran on 128, at head widths up to 128 (every Llama-family, Mistral, Qwen2
  and Phi-3 model tested). A decode launch has one block per head, so with few heads the old block left the GPU mostly
  idle. Each key's values are loaded as whole 8-byte words before they are used. At 2,048 keys the attention launch
  takes 0.30x (TinyLlama) to 0.68x (Phi-3.5-mini) of its old time, and less at every context measured from 64 keys.
- **Decode speed.** At a 2,048-token context, clocks pinned: TinyLlama 1.28x, Qwen2.5-3B 1.09x, Phi-3.5-mini 1.09x,
  Mistral 7B 1.07x the previous build's decode rate. Prefill and 256-wide heads are unchanged.
- **`q8_0` KV against `f16`.** Part of the quantized copy's decode lead was this same block, which `f16` now has too:
  decode with `q8_0` read 0.94x (Qwen2.5-3B) to 0.98x the faster `f16` rate, clocks pinned (it read 1.03x to 1.23x
  against the old one), until the quantized loop below caught up.
- **Quantized decode attention.** The `q8_0`/`q4_0` decode loop now loads each key's K and V blocks before using them,
  unpacks quantized bytes into floats without conversion instructions, and has no branch per block. At 2,048 keys its
  launch takes 0.74x (Qwen2.5-3B) to 0.99x (Phi-3.5-mini) of its previous time and 0.65x to 0.97x of the `f16` launch's;
  decode with `q8_0` reads 0.96x (Qwen2.5-3B) to 0.99x (TinyLlama) the `f16` rate, clocks pinned. Over the configurations
  tested, outputs are unchanged bit for bit except with `q4_0` keys and `f16` values, within 2 ulp.
- **Outputs.** The attention adds the same values in a different order, so greedy text can differ from the previous
  build after many tokens; it stays within the same tolerance of the CPU attention.

**Session 148** - A quantized GPU KV copy no longer costs prefill time: the host copy takes the blocks the GPU encoded

- **No second encode.** When a prefill window runs a whole layer on the GPU, the host copy of the KV now takes the
  `q8_0`/`q4_0` blocks the GPU's KV write already encoded (with the host codec's own arithmetic, so the host holds the
  bytes it held before), downloaded as they are, instead of FP32 rows encoded again on one CPU thread while the GPU
  waited. A quarter of the bytes cross the bus at `q8_0`. Both schedules: the dense KV in one copy, the paged KV one
  copy per page. An `f16` side, and a model whose head width keeps an FP16 GPU copy, download FP32 rows as before.
- **Time to first token.** A 2,048-token prefill with `q8_0`, clocks pinned, in one window: 0.96x the FP16 time on
  TinyLlama, 0.94x on Qwen2.5-3B, 0.88x on Phi-3.5-mini (was 1.84x unpinned), 0.95x on Mistral 7B; in 128-token chunks
  0.88x to 0.96x. Every `q8_0` run of the owner's gate was faster than every FP16 run. Outputs, NLL and greedy agreement are unchanged (re-checked on TinyLlama, Qwen2.5-3B and Phi-3.5-mini).
- **Hardware kit.** `gpu.kv-prefill.<model>` reads the prefill time with `q8_0` against `f16` on each sweep model, in
  one window and in 128-token windows, and fails rather than reading another path when GPU attention, the device prefill
  region or the selected device formats did not open. First run on the reference host: 0.87x to 1.03x.

**Session 147** - Prefill over a quantized GPU KV copy: the attention kernel now runs faster than over the FP16 copy

- **Prefill attention over `q8_0`/`q4_0`.** A prefill window's attention stages each tile of keys and values eight values
  per thread and read (one block scale and two quant words for eight values, where it read a scale and two bytes per
  pair), and the 64- and 128-wide kernels no longer carry the decode loop their decode rows never take (TinyLlama's
  kernel: 196 registers to 127). At a 2,048-token window the attention launch takes 0.90x to 0.95x the FP16 kernel's
  time on TinyLlama, Qwen2.5-3B, Phi-3.5-mini and Mistral 7B (it took 1.26x to 1.49x). The staged values are the
  same floats, so outputs, NLL and greedy agreement are unchanged, bit for bit; the FP16 kernels are unchanged.
- **Time to first token.** A 2,048-token prefill with `q8_0`, unpinned, in one window: 1.09x the FP16 time on
  TinyLlama (was 1.26x), 1.15x on Qwen2.5-3B, 1.17x on Mistral 7B, 1.84x on Phi-3.5-mini; in 128-token chunks 1.05x to
  1.10x, Phi-3.5-mini 1.65x. What remains is the host copy of the KV being encoded to `q8_0` on the CPU after each
  layer, which grows with the KV width (Phi-3.5-mini has 32 KV heads).
- **Fail closed.** The quantized attention launcher refuses a head width that is not a multiple of 32, the width every
  quantized device format needs (the handlers already keep an FP16 copy for such models).

**Session 146** - The GPU's copy of the KV cache is stored in the `--cache-type-k/-v` types: about half the device memory at `q8_0`

- **The device KV follows `--cache-type-k/-v`.** On a CUDA launch with GPU attention, `q8_0` and `q4_0` now apply to the
  copy of each request's KV that the attention kernels read, not just to the host KV: the same GGUF blocks, byte for byte,
  so the layers attending on the GPU read exactly the values the host KV holds. The attention kernels dequantize them in
  registers (decode rows) or while staging their shared tiles (prefill windows); nothing is expanded into a scratch
  buffer. The device writes encode with the host codec's own roundings, and the bytes are tested equal to the host's.
- **Device memory.** 0.531x the FP16 copy per position at `q8_0`, 0.406x at `q8_0` keys with `q4_0` values, 0.281x at
  `q4_0`. On Mistral 7B and an 8 GB card, 22 sessions of 2,048 tokens fit beside the weights against 11 or 12 with `f16`.
  The device-memory reserve taken when weights are uploaded counts the copy at its real size.
- **Quality on the GPU** (greedy agreement with the FP16 copy over 512 tokens; TinyLlama, Qwen2.5-3B, Phi-3.5-mini,
  Mistral 7B): 99.4% to 100% at `q8_0`, 98.6% to 99.6% at `q8_0` keys with `q4_0` values; mean NLL within 0.5% of `f16`.
- **Speed.** A separate attention kernel module, loaded only when a quantized type is selected, reads each head in whole
  blocks; decode rows run on 256-thread blocks (64 slots), so at 2,048 keys a decode launch takes 0.34x to 0.57x the FP16
  kernel's time. The KV write encodes K and V in one launch, one warp per 32-value block. The FP16 kernels are unchanged.
  Decode at 2,048 tokens with `q8_0`, pinned, reads 1.03x to 1.23x the FP16 copy's rate on the four test models
  (Qwen2.5-3B 1.03x; before this decode path it read 0.918x). A 2,048-token prefill with `q8_0` takes 1.21x to 1.31x
  the FP16 prefill time.
- **Prompt sharing** (`--prefix-cache-tokens`) now works beside GPU attention with a quantized type, since the device
  copy holds the host's values. A context shift rewrites a quantized device copy from the shifted host rows.
- **Fallback.** A model whose head width is not a multiple of 32 keeps an FP16 device copy, and the launch prints a
  startup warning naming the reason; the warning that the device copy always stayed FP16 is gone.
- **Hardware kit.** `gpu.kv-quality.<model>` (four sweep models, CUDA) scores the fixed text's mean NLL with the handler
  on the GPU at `f16`, `q8_0` and `q8_0` keys with `q4_0` values, each type held to 1.02x the `f16` NLL, and fails
  when the handler's notice does not name the selected device formats. `gpu.consistency.tinyllama` runs its decode
  batch of eight at each of those types, every batched reply equal to its single-request reply.

**Session 145** - A 4-bit KV cache type, `q4_0`, about 7.1x smaller than the float cache, with its quality measured per model

- **`--cache-type-k q4_0` and `--cache-type-v q4_0`** store the host KV in the 4-bit GGUF block format: 18 bytes per 32
  values, an FP16 scale set by the block's largest value and a 4-bit step per value, about 7.1x smaller than the float32
  rows `f16` keeps and 1.9x smaller than `q8_0`. It goes wherever `q8_0` goes: dense KV (`static`) and paged KV
  (`continuous`), context shift (moved keys re-encoded), prompt sharing (pages shared or rows copied as stored), flushed
  KV blocks (a block names each side's type), `--lora-play`. CPU attention reads the packed rows in place, decoding one
  head's slice at a time inside the attention loop, bit for bit what decoding the whole row gives.
- **Quality, measured on the four sweep models** (CPU; mean NLL over a fixed 2,048-token text against the `f16` cache, and
  the share of 512 greedy tokens where the two caches pick the same token):

  | Model | `q4_0` K and V | `q8_0` K and V | `q8_0` K, `q4_0` V |
  |---|---|---|---|
  | TinyLlama 1.1B | 1.030x, 97.1% | 1.000x, 99.8% | 1.000x, 98.8% |
  | Qwen2.5-3B | 2.02x, 83.6% | 1.001x, 99.2% | 1.006x, 99.8% |
  | Phi-3.5-mini | 1.035x, 98.1% | 0.999x, 99.8% | 1.002x, 99.6% |
  | Mistral 7B | 1.006x, 99.0% | 0.999x, 99.8% | 0.997x, 99.6% |

  Four-bit keys lose most: a block's one scale follows its largest value, and Qwen2.5-3B falls apart with them. Four-bit
  values cost almost nothing beside 8-bit keys, so the 4-bit setting held to the quality bar (NLL at most 1.02x, agreement
  at least 97%) is `--cache-type-k q8_0 --cache-type-v q4_0`: it meets both on all four models and stores 0.76x of
  `q8_0`'s bytes. The how-to gives the per-model figures.
- **`--cache-type-k q4_0` prints a startup warning** naming the measured loss and the `q8_0` keys alternative, on every
  launch (console, server, cluster node logs); the setting stays, since some models lose little with it. `q4_0` values
  print nothing.
- **A GPU launch now says what a quantized cache type does there.** GPU attention reads its own FP16 copy of each request's
  KV, so with `q8_0` or `q4_0` the layers attending on the GPU read unquantized rows and that copy keeps its size; the type
  sets the host rows, which serve CPU attention and session flush and restore. A startup warning says so; it was silent for
  `q8_0`. CPU launches, ROCm, `--gpu-attention off` and the CPU-only handlers apply the type in full and print nothing.
- The quantized row decode now goes through one dispatch for every reader; the `f16` and `q8_0` paths read 1.004x and
  1.001x prefill, 0.997x and 0.995x decode of the build before on TinyLlama at 512 tokens, replies equal (CPU, unpinned).
- Hardware validation kit: `kv-quality.<model>` on the four sweep models (CPU suite) scores the text once with an `f16`
  host KV and once with `q8_0` keys and `q4_0` values, each in a JVM of its own, held to 1.02x.
- New tests: `Q4_0KvCodecTest` (the published block layout on a hand-worked block, clamping, the error against float rows
  and against the uniform-quantization model, every slice equal to the whole-row decode), `DeviceKvTypeNoticeTest`,
  `KvKeyPrecisionNoticeTest`, `KvQuantQualityLiveTest` (opt-in, `-Djuno.test.kvQuality=true`; gates `q8_0` keys with
  `q4_0` values, reads any other pair on request), the kit probe's self-test, and `q4_0` added to the
  paged-against-dense, in-place-against-gathered, prefix-sharing, reclaim, context-shift, write-rows and flush tests.

**Session 144** - Long GPU prompts run attention and the packed matmul in bounded launches, so no single kernel trips a display driver's watchdog

- **A GPU prefill window's attention and its packed K-quant matmuls now run as several launches of bounded work** instead
  of one launch each, on the device prefill region and on the host-staged window path. A window's attention grows with
  the square of its length: on a GTX 1080 one launch over Mistral 7B's heads read 37 ms at 2,048 tokens and 597 ms at
  8,192, and would pass the two-second watchdog a display driver holds a GPU to (the Windows default, for a GPU that drives
  a display) near 16,000 tokens, resetting the device and failing the request. Attention now splits between whole blocks
  of query rows and the matmul between whole 64-row tiles, each launch keeping the geometry the whole window would have,
  so the output is bit for bit one launch's. The budgets keep the heaviest launch under 400 ms on the slowest GPU a kit
  run has measured (a GeForce MX150, scaled from its 2,048-token readings) at any length up to 32,768 positions; a window
  of up to 2,048 positions on the standing sweep models is still one launch. Decode launches are unchanged. On a GTX 1080
  at 32,768 tokens a window's attention runs in 98 to 212 launches, the slowest 58 ms, and Mistral 7B's matmuls in runs
  of 3,392 rows, the slowest 42 ms. Greedy replies on Mistral 7B at 8,192 tokens are identical to the build before, on
  both schedules, and time to first token is unchanged (unpinned).
- The hardware validation kit's `gpu.kernel-timing` probe times the slowest launch the prefill paths make, and adds a
  check at the longest window the device KV holds, 32,768 tokens, against the same 500 ms bar.
- New tests: `BoundedLaunchesTest` (the split: whole blocks, each launch within its budget, every row once, one launch
  for a sweep window, the budgets against the MX150's readings), `BoundedLaunchParityTest` (GPU: a split launch equals one
  launch bit for bit, attention over one cache and over separate caches, with and without a sliding window, and the
  tiled GEMM), a longest-window case in `GpuKernelTimingsTest`, and the probe's second check in its self-test.

**Session 143** - Idle KV pages give their memory back to the heap; `--lora-play` no longer keeps every finished request's KV

- **Paged KV pages left unused for a whole reclaim period are released** (`--schedule continuous`). A page every request has
  released stays in the pool and is reused first, so steady traffic keeps reusing its pages; once the load drops, the pages
  nobody took for a whole period give their memory back to the heap, from a background thread. Before, the pool kept its peak
  forever: on TinyLlama a burst of eight requests left 9,504 idle pages (175 MB) held after the last one finished; two idle
  periods later they are released and the pool holds the one live session's 19.5 MB (CPU and CUDA). Pages in use, a
  session's and a kept prompt's included, are never moved or touched, and replies are unchanged. The period is one minute
  (`-Djuno.kv.reclaimPeriodMs=MS`, `0` turns it off; an invalid value stops startup with an error naming it). A pass running
  beside decoding adds at most 0.96 ms to a decode step's KV writes at 8,192 tokens and a batch of 8, on every sweep model's
  page count (budget 5 ms; `scripts/performance-tests/kv-reclaim-microbench.sh`, unpinned). `/v1/cluster/health` adds
  `kvPagesLive`, `kvPagesIdle`, `kvPagesReclaimed` and `kvPageBytes`. Free page ids are kept as `int`s, so allocating and
  freeing a page no longer boxes one.
- **Fixed: under `--lora-play` every finished request's KV stayed held for the life of the process**, on both schedules: the
  LoRA handlers did not drop a request's KV when it ended. They now release it as every other handler does.
- New tests: `KvBlockPoolReclaimTest`, `KvPageReclaimerTest`, `KvPageCountsTest`, `IntRingTest`,
  `KvReclaimPauseMicrobenchTest`, `PagedKvReclaimHandlerTest`, `HandlerEvictReleasesKvTest`,
  `LocalInferencePipelineKvArenaTest`, and a health case in `InferenceApiServerTest`. The kit's schedule probe checks on the
  continuous schedule that idle pages are reclaimed and a greedy reply is unchanged after the reclaim.

**Session 142** - The hardware validation kit checks JFR's clock on each machine; a reading with no valid repetition is no longer `DONE`

- **The kit checks once per machine that JFR's clock agrees with the operating system's.** Where the CPU's timestamp
  counter is invariant, the JVM converts JFR's counter ticks at the frequency in the processor's name and never measures
  the counter. On a tester's laptop whose counter ran at about 1.99 GHz against the "@ 1.80GHz" in its name, every JFR span
  read 1.107 times too long, so every throughput repetition was withheld. A counter slower than its name would have made
  readings too high, with nothing flagged. Detection now times one JFR event against the operating system's clock; where
  the two differ by more than 1%, every probe reads JFR from the operating-system clock, as it already did where the
  kernel rejected the counter. `host.json` records the ratio (`backend.jfrClockRatio`), and `SUMMARY.txt` and the console
  say which clock the probes read. On the reference host the counter reads 0.9977 times the operating system's clock.
- **A reading probe whose scored reading has no valid repetition is re-run up to twice and then marked `NOISY`**, with
  "<reading> has no valid repetition". It read `DONE` with no number before.
- New tests: `JfrClockCheckTest`, a case in `NoiseRuleTest`, and the clock ratio in the env probe's self-test.
- **New GPU test `DeviceUploadOrderingTest`:** the first GEMV after each K-quant weight upload must equal a GEMV run once
  the device is idle, with two matrices taking turns in one allocation and the scratch grown first, so nothing in between
  synchronizes by accident. It passes on the reference host's GTX 1080. It isolates the suspected cause of a laptop GPU's
  `KQuantGemvRowsTest` failure: a copy from pageable memory may return before its transfer lands, and the GEMV runs on a
  stream that is not ordered after the copy.

**Session 141** - CPU attention reads the KV cache where it is stored; requests share a finished request's prompt KV; a session no longer resumes from another session's prompt

- **A request whose prompt starts like a finished request's starts from that prompt's KV** instead of computing it: many
  clients sending one system prompt, or two users opening with the same message. The reply is unchanged (TinyLlama, CPU and
  CUDA, both schedules: every reply equals the server's with sharing off). On the CPU a second request after a 1,000-token
  system prompt answered in 4.4 s instead of 47.8 s (`static`) and 5.4 s instead of 49.7 s (`continuous`); on a GTX 1080,
  0.94 s instead of 1.33 s and 1.78 s instead of 4.75 s (unpinned). Finished prompts are kept as KV that nothing writes:
  on paged KV the same pages, copied only when written; on dense KV a copy. With GPU attention the shared rows are copied
  into the request's device KV. New flag `--prefix-cache-tokens N` (`JUNO_PREFIX_CACHE_TOKENS`): positions kept, least
  recently used released first; default a quarter of the heap, at most one context; `0` turns it off. The startup line
  states the budget. Never shared: requests with an image, `--lora-play`, cluster nodes, and a `q8_0` host KV beside GPU
  attention; a value above 0 there fails at startup. `/v1/cluster/health` adds `sharedPrefixHits`, `sharedPrefixTokens`,
  `sharedPrefixHeldTokens` and `sharedPrefixBudget`. New tests: `SessionKvLayoutShareTest`, `KvPrefixShareHandlerTest`,
  `SharedPrefixPoolTest`, `SharedPrefixOptionsTest`, `VisionAwareForwardPassHandlerShareTest`, and a common-prefix case in
  `PrefixCacheOwnerTest`; the consistency smoke and kit probe check that repeated prompts count shared-prefix hits.

- **CPU attention no longer copies the KV cache before it reads it.** Paged KV (`--schedule continuous`) is read page by page
  through the request's block table, with no gather into a contiguous buffer. `q8_0` KV (`--cache-type-k`/`--cache-type-v
  q8_0`) is decoded one head's slice at a time inside the attention loop, with no decode of the whole cache per layer. Dense
  F16 KV is read as before. The output is bit for bit what the copied rows gave, on every handler and every CPU attention
  form (single decode, decode batch, prefill window, LoRA). The GPU's device KV copy is unchanged.
- **A decode token on paged or `q8_0` KV no longer allocates two arrays the size of the request's cache.** Allocation per
  token falls to about 0.75x on those lanes; CPU throughput is 0.97x to 1.07x the previous build on TinyLlama at 512 prompt
  tokens across both schedules and both cache types, and greedy replies are unchanged (unpinned, A/B x3).
- **A prefill window's attention runs as one pooled call**, each unit taking the query heads that share one KV head, so a
  `q8_0` row slice is decoded once for all of them rather than once per head.
- **The paged-KV microbench measures the in-place read.** `scripts/performance-tests/gather-tax-microbench.sh` gates attention
  over paged KV at no more than 2% slower than over dense KV at 8,192 tokens, batch 8 and page 16 (exit code 2 over it). It
  reads 6.35% faster there on the reference host, unpinned; the gather path read 6.00% slower. At 32,768 tokens it reads 2.5%
  to 7.8% slower.
- New tests: `KvRowsTest`, `GqaWindowAttentionTest`, `Q8_0KvCodecTest`'s slice decode, and a bytecode check that the vector
  attention head passes no loop-carried vector to a call; the paged KV attention oracle now checks the in-place read.
- **Fixed: a session could resume from another session's cached prompt.** When a session's prompt started with a prompt
  another session had cached (two users opening with the same message is enough), it skipped that prefill and decoded over
  positions it had never written, giving a wrong reply or a failed request; on both schedules. A prefix-cache entry now
  belongs to the session that cached it and is matched only for that session; two sessions with the same opening prompt
  each keep their own. A session that returns to an earlier branch of its conversation no longer resumes over positions a
  later branch overwrote: a session keeps one entry, its latest prompt. New tests: `CrossSessionPrefixHitTest`,
  `PrefixCacheOwnerTest`.

**Session 140** - A failing cluster node leaves its evidence; the kit's noise reading no longer counts its own children

- **`JUNO_NODE_LOG_DIR` keeps what a local cluster's forked nodes leave when they fail.** Each node appends its standard
  error, with its warnings and errors, to `<folder>/<node>.log`, and a JVM that crashes writes its error file there. Without
  it, as before, a node's output is discarded unless `--verbose` is given.
- **When a cluster stops, a node that had already exited is named in a warning**, with its process ID and exit code. A node
  that dies mid-request otherwise shows up only as a closed connection.
- **A failed live check (`./juno test`, the kit's live probes) names its root cause**, such as a reset connection, after the
  exception's own message.
- **The hardware validation kit packs that evidence.** Every probe runs with `JUNO_NODE_LOG_DIR` inside the run folder, and
  the probe's own JVM writes its error file there too. A Java error file's list of environment variables is left out of the zip.
- **The kit's noise rule no longer counts the probe's own short-lived child processes as other programs.** The CPU a child
  used after its last sample was counted as another program's, which marked the CPU kernel width probe noisy on every attempt
  on a 16-thread host. A second in which one of the probe's processes exits is now left out of the reading.

**Session 139** - A warning for Phi-3 files without their window, and KV pages that can be shared

- **A `phi3` file with a 4,096-token context and no `phi3.attention.sliding_window` key is named in a warning at load**, on
  every surface that loads it. Phi-3-mini-4k was trained with a 2,047-token window, and a conversion that omits the key runs
  without it, so its output degrades past 2,047 tokens with nothing else saying so. Juno still applies no window to such a
  file: it does not infer one.
- **The paged KV pool counts the holders of each page, and a page table can start from another table's prefix without
  copying it.** A page held twice is read-only; a table that writes into one first takes a copy of its own, so neither
  table sees the other's later rows. This is groundwork for sharing a prompt prefix across sessions; nothing shares pages
  yet, so apart from the warning no runtime behaviour changed.

**Session 138** - An oracle for paged KV attention

- **Attention over paged KV is now held, bit for bit, to attention over dense KV holding the same rows.** At the attention
  level, every CPU form (single decode, decode batch, prefill window with and without the vector head) is checked over shared,
  recycled and partly filled pages, both cache types, several head shapes and windows, every context length, and after a context
  shift. At the handler level, the continuous schedule's logits equal the static schedule's on LLaMA, Phi-3, Phi-2, Qwen3,
  Qwen3-MoE and the three handlers `--lora-play` serves on, through prefill, chunked prefill, decode across a page boundary and a
  decode batch. Both were shown failing on a deliberately misread page.
- New tests: `PagedKvAttentionOracleTest`, `PagedKvHandlerOracleTest`, with random-weight synthetic models
  (`RandomWeightGgufs`) so a test's logits depend on what attention reads. No runtime behaviour changed.

**Session 137** - Sliding-window attention validated on a model trained with a window

- **Phi-3-mini-4k's 2,047-token window is applied where the model expects it.** On a GGUF conversion that declares
  `phi3.attention.sliding_window = 2047`, teacher-forced NLL over a 3,000-token text past position 2,047 reads 2.63 with
  the window and 10.5 without it, on the CPU and on CUDA; before position 2,047 the two are identical. The KV oracle
  at width 2,047 on a 3,000-token prompt passes on both, with dense and paged KV.
- **Some conversions of that model omit the key**, and Juno then applies no window; `./juno gguf-info` shows whether a
  file declares it.
- New opt-in live tests: `SlidingWindowTrainedLiveTest` (CPU) and `SlidingWindowTrainedGpuTest` (CUDA), run with
  `-Djuno.test.trainedWindow=true` and a heap of about 32 GB.

**Session 136** - The hardware validation kit's first Windows run, and what it found

- **`juno.bat local` and `juno.bat cluster` accept `--temperature`, and `local` accepts `--mmproj-path`.** Each was refused as
  an unknown flag, because `scripts/run.bat` had no space before the opening parenthesis on those lines. A launcher test now
  fails on any comparison written that way.
- **The kit packs and scrubs logs that are not UTF-8.** On Windows a probe's log is in the machine's code page, which stopped
  the packing partway and left a partial zip; a path in such a log is now read as the path it is, so it is still scrubbed.
- **On Windows the kit says whether it is keeping the machine awake**, in its log.

**Session 135** - A decode batch on the GPU runs in the device region, and every reply equals its single-request reply

- **A decode step of several requests (`--parallel` above 1, the continuous schedule) runs on the device** the way one
  request's step does, on the layers the single-request decode region runs whole: each layer takes one upload of the
  residual rows (none when the previous layer ran there) and one download of K, V and the layer output, and the host
  waits once per layer. On a GTX 1080, 8 concurrent clients read 1.77x to 2.32x the aggregate throughput of `--parallel 1`
  on the four sweep models (was 0.65x to 0.77x), at 0.43x to 0.58x its mean latency, so `8` now suits a GPU API server too.
- **Each weight is read once per layer for the whole batch**, by a new packed K-quant matmul over up to 8 activation rows
  (wider batches take several launches), against once per row before. It reproduces the single-row kernel's per-lane
  accumulation, so it runs in the same order and rounds the same.
- **A request's reply does not depend on what it is batched with, on the GPU as on the CPU.** Every row of a batched step is
  bit for bit that request's single-request decode (held to it on random Q4_K, Q5_K and Q6_K weights across the LLaMA, Qwen2,
  Qwen3 and Phi-3 layouts, and on real weights over 64 greedy tokens at batches of 2 and 8); through REST, 0 of 8 batched
  replies differ on the consistency prompts on every sweep model.
- **Handlers without the device region** (Phi-2, Qwen3-MoE) keep the host-driven batch and say so once at startup.
  `JUNO_BATCH_DECODE_REGION=off` keeps every batch on the host-driven path, for comparison; cluster launchers forward it.
- **`--lora-play` says what a batch does.** With batching on, startup now states that the adapter's decode runs one request
  at a time, outside the batched decode; replies do not change and batching adds no decode throughput there.
- **A cluster says what a batch does.** With batching on, a pipeline or tensor-parallel cluster now states at startup that a
  batch decodes one request at a time on each node, because the batched device decode runs in local mode only. Replies do not
  change. With 8 concurrent clients on TinyLlama on the GPU, `--parallel 8` read 0.38x (pipeline) and 0.81x (tensor) the
  aggregate throughput of `--parallel 1`, as it did before this work (0.31x, 0.82x), so `--help` and the howto now recommend
  `8` for a local server and `1` on a cluster.
- **`gpu.consistency.tinyllama` (hardware validation kit) now decodes 64 tokens in a batch of 8** and compares each reply with
  the single-request reply.

**Session 134** - The Windows launchers at parity with the Linux one

- **`juno.bat` takes every subcommand, flag and environment override `./juno` takes**, and passes the same options on.
  New on Windows: the `gguf-info` and `health` subcommands; `--gpu-attention`, `--gpu-residency`, `--context-shift`,
  `--prefill` (cluster) and `--health`/`--health-port`; the overrides `USE_GPU`, `JUNO_EMBEDDINGS`, `JUNO_POOLING`,
  `PREFILL_MODE`, `JUNO_GPU_RESIDENCY`, `JUNO_GPU_ATTENTION`, `JUNO_CONTEXT_SHIFT`, `HEALTH_PORT` and, for `merge`,
  `JUNO_USE_GPU`. `local --lora-play` was read and not passed on, so no adapter was applied; it is now. `test` ran the
  thin `juno-master` jar, which lacks its dependencies and stopped at the first node class; it runs the shaded one.
  A unit test reads both launchers and fails when a subcommand, a flag, a forwarded option or a jar differs.
- **`juno.bat` prints no debug lines and writes nothing to the registry.** Its 21 `[DBG]` lines are gone, and so is
  the `HKCU\Console` write that turned on colours for every console program: the entry points that print colour turn
  on virtual-terminal output for their own process, as they already did.
- **Help text no longer ends a batch block early.** Inside `if ... ( ... )`, `cmd.exe` ends the block at the first
  closing parenthesis that is neither escaped nor quoted, so help text such as `(default 50)` ended the `--help` block of
  `cluster`, `local`, `lora` and `test`, and the `--hf` notices ended their one-line blocks. Each help text is now a
  label of its own and the notices escape their parentheses; a unit test holds the rule.
- **`juno.bat` puts the CUDA toolkit on `PATH` from `CUDA_PATH`, `CUDA_HOME` or the installer's default folder**, with
  `bin\x64` (the 13.x layout) ahead of `bin`, so no call to `set_cuda_env.bat` is needed first.
- **`--health-port N` sets the health sidecar's port** on every OS. The launchers printed the port while the sidecar
  listened on 8081 whatever it said; a value that is not a port is refused.

**Session 133** - Same behaviour on every OS: line endings, local cluster nodes, merge output, training files

- **Text is checked out with LF on every OS** (`.gitattributes`), whatever `core.autocrlf` says, and batch files with
  CR LF. A Windows checkout made with Git's installer default used to write CR LF into the test fixtures, the PTX
  kernels and the model-quality text the kit's quality probes score. The PTX compiles to the same binary either way;
  the quality text does not read the same: TinyLlama's mean NLL on it reads 2.397 nats with CR LF against 2.456 with
  LF. A batch file with LF line ends, which a checkout without that conversion wrote, is misread by `cmd.exe` around
  its labels.
- **A local cluster's nodes listen on the loopback address only.** The coordinator reaches them on this host, so a
  desktop firewall (Windows asks the first time a program listens on a network interface) has nothing to ask about. A
  node started on its own still listens on every interface; `-Dnode.bind=<address>` names one, and an address that does
  not resolve stops the node with one line.
- **A local cluster stops its nodes through their shutdown hooks on every OS.** It closes each node's standard input,
  and the node exits as it would on a signal: its gRPC server drains and, with `--jfr`, its recording is written. A node
  still running 10 s later is ended. Ending the process directly runs no hook on Windows, so a node's recording was
  lost there. A coordinator that dies takes its nodes with it, since their input closes too.
- **`juno merge` refuses an output that is the model file or the `.lora` checkpoint.** The output was opened empty
  while the model was still being read, so the model was destroyed. The check compares files, not names: another
  letter case on Windows, a link or a `./` path counts.
- **`/train-file` reads CR LF line ends as LF**, so a text saved on Windows trains the same adapter as the same text
  saved on Linux. Before, every line end added a CR token to the training data. Grammar files (`--grammar-file`)
  already read the same with either line end; a test now holds that.

**Session 132** - Hardware validation kit: the longest single GPU kernels timed against the display-driver watchdog;
the CUDA libraries in the environment reading; the launcher's debug lines and registry writes checked

- **A new kit probe, `gpu.kernel-timing`, times the longest single kernels Juno launches** at the standing sweep
  models' shapes, each launch alone between two CUDA events: prefill attention over one window on each model's heads,
  the tiled K-quant matmul at Mistral 7B's feed-forward shapes, and the LM head at Qwen2.5-3B's vocabulary. A display
  driver's watchdog (two seconds by default on Windows, on a GPU that drives a display) stops any single kernel that
  runs longer, so the probe holds the slowest launch to 500 ms. It runs in the `quick` and `gpu` suites, in about
  10 s. On the GTX 1080 under Linux the slowest launch at a 2048-token window is Mistral 7B's prefill attention,
  37.4 ms. Attention time grows with the square of the window: 150 ms at 4096 tokens and 597 ms at 8192. On the GPU
  one prefill window covers a whole prompt, so a prompt of about 16,000 tokens in one window would reach two seconds
  on that GPU.
- **The `env` reading names the CUDA libraries Juno loaded and where from**: a file found on `PATH` or under
  `CUDA_PATH`, or the name the system loader resolved (`libcudart.so.12`, `libcublas.so.12` and `libcuda.so.1` on
  Linux). When CUDA is unavailable it gives the one-line reason. `CudaAvailability.loadedLibraries()` and
  `unavailableReason()` expose both to embedders.
- **The launcher probe also checks that the launcher prints no `[DBG]` lines**, on every system, and on Windows that
  it writes nothing to the registry: the last-write time of `HKCU\Console`, read before and after, must not move. On
  Windows both checks fail on the current `juno.bat` until its debug lines and registry write are removed.

**Session 131** - CUDA libraries found per operating system; CUDA and ROCm refuse in one line where they cannot run

- **The CUDA libraries are looked for per operating system** (`CudaLibraryLocator`). Linux tries the same names as
  before: `libcuda.so.1`, `libcudart.so.12` and `libcublas.so.12`, then the unversioned names. Windows tries
  `nvcuda.dll`, then `cudart64_12.dll` or `cudart64_13.dll` and the matching `cublas64_NN.dll`, on `PATH`, in
  `%CUDA_PATH%\bin` (the CUDA 12.x layout) and in `%CUDA_PATH%\bin\x64` (the 13.x layout), then through the system
  loader. 12.x is preferred, since it is the last runtime that runs Maxwell, Pascal and Volta GPUs and every newer GPU
  runs it too, and cuBLAS is always taken at the runtime's major version. A cuBLAS DLL found in a folder loads its
  `cublasLt64_NN.dll` from the same folder first. Not yet run on a Windows machine: until it has, CUDA on Windows is
  unverified, and the Windows launchers still lack the CUDA setup.
- **The error names the fix for the operating system**: `LD_LIBRARY_PATH` on Linux; on Windows, `CUDA_PATH` and which
  runtime suits which GPU generation; the NVIDIA driver when the driver library is missing. When a DLL is found but does
  not load, the error names it and says a library it needs may be missing.
- **CUDA on macOS and ROCm outside Linux refuse with one line** before any library is loaded, for example "ROCm is not
  supported on Windows: Juno's ROCm backend runs on Linux only. On Windows Juno uses CUDA or the CPU." A backend forced
  with `-Djuno.gpu.backend` that cannot run now carries that reason, or the library it could not load, in its error.
- **Every CUDA runtime, cuBLAS and driver binding was checked against its C declaration** for Linux and Windows. None
  passes a C `long`, the one type whose size differs between the two, so the bindings are the same on both.
  `cudaGetDeviceProperties` binds its `_v2` name where the unversioned one is not exported; the unversioned one is still
  bound where it is, as before.

**Session 130** - Hardware validation kit: re-run notes, the perf-compare row and the GPU backend in `ingest`'s draft

- **A re-run's note ends in one full stop.** It read "attempt 1 re-run: other processes used 6% of the CPU;." in
  `SUMMARY.txt`, the HTML report and the progress line; a reading still noisy after its re-runs ended its note in "`;`".
- **`ingest` writes `README-row.md` in the perf-compare table's four columns**: the entry; the run (reference or
  remote), host, Juno commit, kit jar, suite, "unpinned" and status counts, and for a compared run how many items
  differ; what the entry records; its INDEX link. Before, it wrote two cells and the row had to be rewritten by hand.
- **`ingest`'s coverage section names the GPU backend.** A GPU probe that needs no particular backend runs on the one
  Juno selects, CUDA before ROCm, so on a CUDA host the ROCm row counts CUDA runs. A line above the table now says which
  backend ran ("CUDA", "ROCm", both, or none), read from Juno's backend probe in the manifest.

**Session 129** - CPU prefill no longer slows down 2x to 5.5x in some JVMs

- **The CPU batched matmul (prefill at window width) kept its speed in every JVM.** Before, C2 compiled its four-row
  kernels with boxed float accumulators in some JVMs and not others: every vector add and subtract then allocated, the
  collector ran about ten times a second, and a 573-token TinyLlama prefill window took about 34 s or 91 s instead of
  about 17 s. It happened in 6 of 10 runs of the hardware validation kit's CPU live probe on the reference host, never
  in 7 runs of the same command outside it. The accumulators were loop-carried vectors that the kernels called
  methods on; C2 types such a value inexactly while it parses the loop and binds those calls through the JDK's shared
  type profile, which every caller shares; once another vector shape has been profiled there, C2 boxes them. The
  kernels now pass an accumulator only as an argument (`f0 = term.add(f0)`), so every receiver is a freshly computed
  vector C2 types exactly. Outputs are bit for bit the earlier kernels'; greedy replies are the same. On the fixed
  build the probe's window read 17.8 to 21.6 s in 20 runs of 20. `CpuKernelVectorEscapeTest` checks the rule from the
  bytecode; `CpuGemmProfilePollutionTest` runs the kernels' lane operations at 64 and 256 bits first and then measures
  the matmul at prefill width: nothing allocated per call (the earlier kernels: about 8.5 GB per call).
- **No cost on the fast path.** Pinned, same hour, three runs each against the earlier kernels on TinyLlama,
  Qwen2.5-3B, Phi-3.5-mini and Mistral 7B: CPU prompt processing 0.965x to 1.040x at 512 prompt tokens and 1.004x to
  1.037x at 128; generation 1.003x to 1.015x; allocation per token in the measured request 0.984x to 0.995x; greedy
  output identical in every run; LoRA training and playback unchanged
  (`docs/perf-compare/20261105T040822Z-cpu-prefill-jit-gate/`).
- **Known, not changed:** the decode kernels, the attention head and the 256-bit forms carry vectors the same way. In
  the reproducer the decode matvec also allocated, in some JVMs, after the same pollution; it has not been seen to slow
  down in a real run.

**Session 128** - Hardware validation kit; CPU batched decode equal to single-request decode; the static batch collector holds its window

- **New `juno-kit` module and launchers, `./juno-kit.sh` and `juno-kit.bat`.** A tester with hardware the
  maintainers lack (another CPU vector width, an AMD GPU, Windows, macOS, arm64) runs one command and sends back one
  zip. The tester needs only JDK 25+ and Maven 3.9+. The launcher is a source file the JDK runs before anything is
  built. It checks the JDK, Maven, disk and network, builds Juno, and detects the machine: OS, CPU feature flags,
  the JVM's vector widths, RAM, power, GPUs, and Juno's own CUDA and ROCm probe. Each of 74 probes is listed as
  runnable or not, with the reason. The tester's guide is `juno-kit/README.md`; `docs/howto.md` has the reference.
- **Probes cover every surface:** unit tests (and the `gpu` and `rocm` groups), the ten live checks per model
  family on the CPU and the GPU, consistency, grammar, tools, context policy, long prompts, GPU residency and the
  packed K-quant path, CPU kernels and the 128-bit against 256-bit width comparison, output quality (mean NLL),
  throughput at 128, 512 and 2048 prompt tokens, schedules, LoRA train, play and merge, vision, and the `juno`
  launcher. Each runs in a fresh JVM with a timeout. A failure is recorded with its log, and the run continues.
- **Suites:** `quick` (TinyLlama, 32 to 45 min on the reference host), `cpu`, `gpu` and `all` (about 11.5 to 16.5 h),
  and `custom`. Options: `--budget` keeps the highest-priority probes that fit; `--plan` shows the time, downloads
  and disk and writes nothing; `resume` and `pack` handle an interrupted run. The estimate is calibrated to the
  machine before the run and refined as probes finish.
- **Readings follow the benchmark harness's outlier rule.** A reading is re-run, up to twice, when its repetitions
  spread by more than 15% of the median, when other processes used more than 5% of the CPU, or when the GPU was
  busy. If it is still noisy, it is marked `NOISY`. The kit keeps the machine awake without admin rights, and
  says at each stage whether the tester may use the computer.
- **Models:** six models from Hugging Face at pinned commits. Downloads resume when interrupted, and each file is
  verified by SHA-256. `HfGgufFetcher.downloadPinned` fetches a named file of any extension at a fixed commit.
- **Privacy:** user name, home directory, host name, and IP and MAC addresses are replaced in every packed file.
  JFR recordings are never packed, and nothing is uploaded. A failed build still produces a zip with its build log.
- **`juno-kit.sh ingest <zip>`** drafts a performance-report entry from a returned zip. Its correctness readings
  (mean NLL, argmax agreement, checks, greedy replies) are compared with the reference run at the same commit.
  Throughput is never compared across hosts.
- **`CoverageTest` fails while anything lacks a probe:** a cross-surface row, a supported architecture, a smoke or
  compare script, or a feature. `ForwardPassHandlerLoader.supportedArchitectures()` lists the architectures.
- **CPU batched decode is now bit for bit the single-request decode.** This covers the static schedule at
  `--parallel` 2 or more and the continuous schedule's decode steps. On the default integer kernels, a batch's
  matmul and attention took a different summation order from the single path, and a greedy reply at a near tie
  could change with what else was batched with it. On an ordinary greedy prompt (pinned run), 23 of the previous
  build's 84 batched replies differed from the single reply; none do now. New `CpuIntegerDecodeBatch` runs the single-row
  kernel's own row function for each request.
  - Pinned aggregate throughput against the previous build: 1.01x to 1.21x at `--parallel` 2, 4 and 8 on TinyLlama
    and Qwen2.5-3B, and 0.98x to 1.00x at `--parallel 1`.
  - Unchanged: single-request CPU generation and prompt processing, the GPU, and LoRA training and playback.
- **The static batch collector now holds a batch open for `--batch-window-ms`** after the first request, or until
  the batch is full, as the flag always said. Before, it took only the requests already queued.
  - 8 concurrent clients, `--parallel 8` against `--parallel 1` (unpinned): CPU 1.17x (TinyLlama) and 1.08x
    (Qwen2.5-3B) aggregate t/s; GPU 0.75x and 0.68x, because a batched GPU decode step runs outside the
    device-resident region a single request uses.
  - `docs/howto.md` and `--help` now recommend `--parallel 8` on the CPU and `1` on the GPU.
- **Constrained decoding no longer switches alternatives mid-sequence.** Under `root ::= "yes" | "no"` the grammar
  accepted `yno`: an alternative could be entered from any position of a sequence, not only from its start. This
  affected every grammar with alternatives: JSON Schema, tool calls and `x_juno_grammar`.
- **The native stream escapes control characters.** `/v1/inference/stream` passed control characters other than
  newline, carriage return and tab into its JSON strings raw, which JSON forbids; a byte-fallback token can decode
  to one. They are now written as unicode escapes.
- **`./juno cluster --cpu` keeps its forked nodes on the CPU.** The forked nodes now receive the launcher's GPU
  choice (`JUNO_USE_GPU`), as they already received the KV, schedule and residency settings. Before, they took the
  GPU wherever one was usable.
- **`ModelLiveChecks` takes a backend** (`AUTO`, `CPU`, `CUDA`), so its checks can be held to one device; `./juno
  test` keeps `AUTO`.

**Session 127** - Faster CPU kernels: 1.3x to 1.7x faster CPU generation, 2x to 4x faster CPU prompt processing

- **Q6_K weights decode in 128-bit vector lanes** instead of a scalar integer loop, with output bit-identical to the
  loop it replaces, and the **Q4_K decode kernel does less work per weight** (sub-block sums scaled in float lanes, one
  horizontal sum per row, scales decoded once per block). Pinned at 3.5 GHz on Mistral 7B's shapes, Q4_K costs 0.93
  core cycles per weight on one thread (was 1.52) and Q6_K 2.13 (was 5.41).
- **CPU prompt processing:** prompt attention now runs on the `--threads` pool in every CPU model handler, with each
  attention head's dot products and value sums in vector lanes. The prompt matmul takes four prompt rows per pass and
  unpacks its weights in vector lanes. Long prompts gain most: attention took at least 48% to 65% of the CPU time of a
  2048-token prompt, on one thread.
- **Measured, pinned, against the previous build** (four standard models, 12 threads, median of three): prompt
  processing 1.9x to 2.1x at 128 tokens, 2.3x to 2.7x at 512 and 3.3x to 4.4x at 2048; generation 1.3x to 1.7x.
- **Against the reference engine** (pinned, 12 threads): CPU generation 0.26x to 0.34x (was 0.215x to 0.238x); prompt
  processing 0.43x to 0.52x at 128 tokens (was 0.22x to 0.26x), 0.42x to 0.51x at 512 (was 0.17x to 0.20x) and 0.38x
  to 0.41x at 2048 (was 0.09x to 0.12x). Details are in `docs/performance.md`, "CPU decode and prefill kernels".
- **Output quality is unchanged within measurement:** mean negative log-likelihood over 2,048 tokens is within 0.21% of
  the float kernels' on all four models, and greedy replies are identical to the previous build's on the CPU smoke.
- **CPU lane width per JVM:** the integer kernels run 128-bit lanes on every host by default; 256-bit kernels exist for
  hosts with AVX2 and are opt-in with `-Djuno.cpu.integerWidth=256` until measured on such a host. The startup line
  names the width in use and the host's preferred width; any other value is refused at startup.
- **Unchanged:** GPU throughput (0.97x to 1.01x), LoRA training and playback. CPU vision answers in 0.56x the time.
- **Allocation is counted inside the measured request.** The JFR metrics extractor adds
  `jdk.ThreadAllocationStatistics.bytes_in_recording` (each thread's growth inside the recording), and
  `compare-llama-cpp.sh` result files carry `allocated_bytes_per_token_in_recording` beside the whole-thread figure,
  which also counts model load and warmup. Recordings are read by the harness tree's own jar whichever jar ran, so
  both sides of an A/B share one definition. Measured requests allocate what the previous build's do (0.98x to 1.01x).
- New `smoke-cpu-kernels.sh` compares CPU greedy output against an earlier build.

**Session 126** - Qwen2 and Qwen2.5 decode run in the GPU-resident region (about 2x faster generation); faster GPU prompt processing on Phi-3.5-mini

- **The device-resident decode region (`--gpu-residency`, on by default on CUDA) now covers Qwen2 and Qwen2.5.** It
  rotates their split-half RoPE pair layout and adds their Q, K and V projection biases on the GPU, so the whole
  decode layer runs there as on the other LLaMA-family models. Before, these models kept the op-at-a-time path.
- **Measured on Qwen2.5-3B (GPU, unpinned):** 17.1 ms per generated token, was 36.2 (2.1x); per token 2 host-to-device
  copies and 37 device-to-host copies (one per layer plus the logits), were 361 and 289.
- **Output:** the region's kernels compute what the op-at-a-time path computes, bit for bit, apart from the RMS norm's
  summation order (GPU against CPU). Greedy output matched over 32 tokens on the residency smoke; on a degenerate
  prompt it can part after a few tokens, as on TinyLlama and Mistral 7B. `--gpu-residency off` keeps the old path.
- **GPU prompt processing on Phi-3.5-mini: a 512-token window takes 21% less time, a 2048-token window 15% less**
  (unpinned: 767 to 602 ms, and 3.63 to 3.10 s). Two host costs are gone:
  - **Host KV memory is reused across requests.** A finished request's host KV cache now goes to the next request
    instead of being allocated again, which removed the allocation and the garbage collections it caused (11% of a
    512-token window). An idle server keeps one request's host KV on the heap. A reused cache never exposes an
    earlier request's values: positions the new request has not written read as zero. The continuous schedule's paged
    KV is unchanged.
  - **K and V are copied once.** The GPU prefill window writes K and V into the host KV cache straight from the
    download, not through a second copy (9% of the window).
  - **Same output:** logits and the host KV cache are bit-identical to the GPU path without the window region, on
    TinyLlama, Qwen2.5-3B, Phi-3.5-mini and Qwen3-1.7B. The LLaMA family and Qwen3 take both changes too.
- **Pinned closing measurement** (same-hour A/B against the previous build, median of three, 512-token prompt):
  - Qwen2.5-3B generation is 1.84x and Phi-3.5-mini prompt processing 1.20x.
  - Every other model reads 0.999x to 1.030x.
  - Allocation per token is 0.90x to 0.99x.
  - The CPU path, vision and LoRA are unchanged.
- **Against the reference engine (GPU):** generation is now 0.78x to 1.07x on the four standard models, Qwen2.5-3B
  0.83x from 0.42x. Prompt processing is 0.73x to 0.83x at 512 tokens and 0.60x to 0.73x at 2048, Phi-3.5-mini
  lowest at both. Details are in `docs/performance.md`, "Qwen2 decode on the device and host KV reuse".
- **JFR metrics report native-call samples.** The metrics extractor now reads `jdk.NativeMethodSample` as well as
  `jdk.ExecutionSample`: `jdk.NativeMethodSample.count` and `.top_methods.<method>.samples`, ten entries at most, and
  `compare-llama-cpp.sh` result files carry them as `native_sample_count` and `top_native_methods`. A thread inside a
  native call, such as a GPU driver call, is invisible to the Java-side sampler, so on a GPU run the old hot-method list
  showed only the host work between device calls. Idle native waits are counted too: compare runs by method name.

**Session 125** - CPU inference runs integer dot products: about 2.5x faster generation, 3x to 5x faster prompt processing

- **CPU matmuls over Q4_K, Q5_K, Q6_K and Q8_0 weights quantize the activation to 8 bits once per matmul and run
  integer dot products** over the packed weights, scaled once per weight block, instead of expanding every weight
  to a float. Decode uses 128-bit Vector API lanes (Q4_K, Q5_K) or scalar integer loops (Q6_K, Q8_0); prompt
  processing uses a new cache-blocked matmul that unpacks each weight block once and multiplies it against every
  prompt row while it is in cache.
- **Measured on the four standard models (CPU, 12 threads, unpinned):** generation 7.75 t/s on TinyLlama 1.1B (was
  3.14), 2.58 on Qwen2.5-3B (1.08), 2.22 on Phi-3.5-mini (0.90), 1.30 on Mistral 7B (0.51); 128-token prompt
  processing 16.8, 6.24, 4.86 and 2.65 t/s (was 6.11, 1.99, 0.91 and 0.86). Phi-3's CPU prompt processing and every
  model's Q6_K weights now take the batched path; before, they were processed one prompt token at a time.
- **Pinned closing reading:** against the reference engine at 12 threads, CPU generation 0.215x to 0.238x and prompt
  processing 0.224x to 0.256x (were 0.092x to 0.121x and 0.049x to 0.103x). GPU, LoRA and vision throughput are unchanged or
  faster, and GPU greedy output is identical to the previous build.
- **Output quality is unchanged within measurement:** over 2,048 tokens of text, the mean negative log-likelihood
  with the integer kernels is within 0.1% of the float kernels on all four models (0.99935x to 1.00061x), and the
  most likely next token agrees at 98.8% to 99.8% of positions.
- **Results are bitwise repeatable.** The same request gives the same logits on every run.
- **Needs `--add-modules jdk.incubator.vector`**, which the launchers pass. A JVM without it (an embedder's, for
  example) uses the float kernels as before; the startup log names the kernels in use. `-Djuno.cpu.integerKernels=false`
  selects the float kernels explicitly.
- **LoRA training is unchanged**: its frozen forward stays on the float activation, which its backward pass
  differentiates exactly. LoRA playback, vision (the moondream2 text prefill), both schedules and cluster nodes use
  the integer kernels.
- **CPU decode allocates about 0.2 MB per generated token instead of about 20 MB** on Mistral 7B: per-layer
  arrays now live in per-thread buffers, and every handler stopped building (and discarding) a full set of KV
  tensors on each call for a request that already had one. `MatVec` gains `sgemvInto`, the non-allocating form of
  `sgemv`.
- **`--threads N` (`JUNO_THREADS`) sets the CPU matmul thread count** for `local`, `cluster` (per node; without it
  each node takes an even share of the cores) and `lora`, and `JunoPlayer.Builder.threads(N)` for embedders. Every CPU
  matmul runs on one persistent pool of exactly that many threads; it measured the same speed as the previous
  fork-join dispatch, and unlike it can be sized at any time. A value that is not a positive integer is refused at
  startup. The former `-Djuno.simd.pool.size`, which sized a pool nothing used, is refused with an error naming
  `--threads`.
- New measurement tools: `scripts/performance-tests/cpu-decode-kernel-variants.sh`,
  `cpu-prefill-kernel-variants.sh`, `cpu-dispatch-microbench.sh`, `read-bandwidth-microbench.sh` and
  `JfrSpanBreakdown.java`.

**Session 124** — Sliding-window attention where a model file declares it

- **Juno reads a model's sliding window and applies it**, with no flag: `<arch>.attention.sliding_window` gives
  the width, and `<arch>.attention.sliding_window_pattern` which layers use it, either one boolean per layer or an
  integer period whose last layer attends globally. A windowed layer's token attends to the last `W` keys only.
- **Every path honours it**: CPU and CUDA attention at prefill, decode and `--parallel` multi-stream decode, the
  device-resident decode and prefill regions, dense and paged KV, every handler family, `--lora-play`, and LoRA
  training, whose backward pass sends the keys outside the window no gradient. Pipeline and tensor-parallel shards
  read the pattern at the model's own layer numbers.
- **Nothing changes for a model that declares no window**, and the CPU attention is bit-for-bit the same.
  Phi-3.5-mini declares a 262,144-token window against its 4,096-token limit, which therefore never applies.
- **A malformed window is refused at load**, naming the key (for example a pattern with the wrong number of
  layers), rather than guessed at.
- **Context shifting on the GPU no longer stalls the stream.** The device copy of the KV cache is now shifted in
  place on the GPU (kept rows moved, moved keys rotated there) instead of being converted and re-uploaded from the
  host. At 32,768 positions the shifting step drops from 16x an ordinary decode step to 2.5x on TinyLlama, and the
  shift itself from 2.9 s to 0.5 s on Mistral 7B. `scripts/performance-tests/context-shift-step-bench.sh` measures
  it.

**Session 123** — Context shifting: long conversations continue instead of failing at the context limit

- **Opt in with `--context-shift on`**, or per request with `x_juno_context_shift` (chat completions),
  `contextShift` (native API), `JunoPlayer.Builder.contextShift(true)` or `JunoHttpClient.withContextShift(true)`. A
  request that reaches the context limit drops the oldest half of the tokens after its system prompt and continues.
  Off by default: without the opt-in a request still fails at the limit, as before.
- **The kept keys are rotated to their new positions, not recomputed.** Every handler family shifts: LLaMA, Mistral,
  Qwen2, Phi-2, Phi-3, Qwen3, Qwen3-MoE, and `--lora-play`. On real models the shifted request's next-token logits match
  an independently rotated cache to within 1e-4 on the CPU. On CUDA the device copy attention reads is rebuilt after the
  shift, so GPU attention and the device-resident decode region keep running; there the difference is no larger than
  between device and host attention without a shift.
- **Phi-3.5-mini shifts at 4096 tokens**, its original training context, so a long Phi-3.5 conversation never reaches
  the long-context RoPE factors.
- A prompt longer than the context is cut to its system prompt plus its latest tokens before the first forward pass.
  Static `--parallel` batches shift only the member that reaches the limit; `--schedule continuous` shifts per slot.
- Refused up front, with HTTP 400 or a startup error: cluster and tensor-parallel deployments, `--spec-type
  draft-simple`, and a system prompt filling half the context. A request with an image fails at the limit rather than
  drop its image tokens.
- `./juno test` runs a tenth check: context shift past a 192-token limit on both schedules, on the real model.
- **A request that fails mid-generation now releases its KV cache.** Before, a request without a session that
  failed (for example at the context limit) kept its cache for the life of the server: about 3 GB of heap on
  Phi-3.5-mini near 4096 tokens, enough to make the next request run out of memory. This applies to single requests,
  `--parallel` batches and `--schedule continuous`.
- Ending a session of several thousand tokens no longer fails with a stack overflow.

**Session 122** — Long prompts and GPU decode, measured at the close

- **Prompt processing no longer slows down as the prompt grows.** Against the reference engine on the GTX 1080, with
  clocks pinned, a 2048-token prompt is now processed at 0.54x to 0.71x the reference engine's speed, up from 0.10x to 0.18x, and a
  512-token prompt at 0.59x to 0.83x, up from 0.23x to 0.47x. GPU attention over a 2048-token prompt is 10x to 17x
  faster than before this work, and attention is now 9% to 13% of a 512-token prompt's time instead of about half.
- **Generation with the default flags**, now running each decode layer on the GPU: 0.77x of the reference engine on
  TinyLlama (was 0.36x), 0.86x on Phi-3.5-mini (was 0.55x), 1.03x on Mistral 7B (was 0.63x). Qwen2.5-3B, whose layout
  the device-resident decode path does not cover, is unchanged at 0.42x.
- Against the build before this work, in a same-hour comparison: generation 1.00x to 2.32x, prompt processing 1.71x to
  2.71x, 0.81x to 1.00x the memory allocated per generated token. CPU inference, vision and LoRA are unchanged.

**Session 121** — GPU attention at decode reads its keys directly

- **Decode attention on CUDA is 3.6x to 18x faster per layer.** For one decoded token the GPU attention kernel
  staged every 32 keys through shared memory between two synchronisations, work that only pays off when many
  prompt rows share the keys. A decoded row now reads its keys directly. Measured on the GTX 1080 at one decoded
  token: Qwen2.5-3B attention per layer 19 us instead of 275 us at 576 keys of context, Mistral 7B 34 us instead
  of 325 us, and 61 us and 107 us at 2048 keys. Output is unchanged to the bit, and prompt processing is
  unchanged.
- This removes a generation slowdown on Qwen2.5-3B, the one standard model that does not use the device-resident
  decode region: generation read 0.95x of the build before the tiled attention kernel and reads about 1.01x in an unpinned check.
  The other models gain most at long contexts.
- Attention heads 256 values wide no longer produce invalid output when decoding on the GPU. No supported model has
  heads that wide.

**Session 120** — The real-model check prefills 2048 tokens on the GPU

- **`./juno test` and `ModelLiveRunnerIT` check 9 add a 2048-token leg on the GPU.** The long-prompt check already
  prefilled 512 tokens three ways, one token at a time, as one static window and in 32-token continuous chunks, and
  required the same first greedy token. It now does the same at 2048 tokens when CUDA is present, capped where the
  model's context cannot hold the prompt and the generated tokens (TinyLlama: about 2,000 tokens), and both lengths
  also require the prompt and the generated tokens to fit the model's context. On the CPU backend the 2048 leg is not
  run, because three 2048-token prefills of a 7B model take hours; the check's output says so. All five standard GPU
  models pass both legs.
- The full product matrix was re-run with the decode region on by default (CPU and CUDA, both schedules, local mode,
  pipeline and tensor clusters, LoRA training and playback, vision, both REST surfaces). Every check passes. Vision
  and LoRA speeds are unchanged against the build before the attention work, and vision captions are identical.

**Session 119** — The device-resident decode region is on by default

- **`--gpu-residency` defaults to `auto`.** On CUDA, single-sequence decode now keeps the whole layer on the
  GPU by default on the LLaMA family (Llama, Mistral, TinyLlama), Phi-3 and Qwen3 with K-quant weights. In two
  full GPU sweeps of the four standing models, region off and then on, from one build in one session, generation
  ran 1.99x faster on TinyLlama, 1.56x on Phi-3.5-mini and 1.58x on Mistral 7B. Qwen2.5-3B, which the region does
  not cover, and prompt processing are unchanged. Allocation per generated token is 13% to 19% lower.
- **Greedy output can change on LLaMA-family models.** The region sums its RMS norms in a different order than
  the previous default path. Over 64 generated tokens the text is unchanged on Phi-3.5-mini and Qwen2.5-3B, but
  on TinyLlama and Mistral 7B it parts from the previous default after a few dozen tokens.
  `--gpu-residency off` restores the previous path.
- **`auto` is quiet where the region does not apply.** Under `auto`, a launch that cannot use the region (the CPU
  backend, LoRA training or `--lora-play`, Qwen2 and the other uncovered architectures) prints nothing on the
  console, and the CPU backend and LoRA log nothing. An explicit `--gpu-residency on` still says each decline
  once, on the console and in the log.
- A GPU benchmark taken with the engine's defaults now runs the region, so its generation figures are not
  comparable with earlier default-flag runs.

**Session 118** — CUDA graph replay measured for the decode region and not adopted

- **The decode region keeps launching its kernels one by one.** Each decode layer's device work was
  captured as a CUDA graph and replayed, against the shipped launches, on TinyLlama and Mistral 7B. Output
  was bit-identical, but even with every kernel argument held fixed, the most replay could save, it saved
  2% to 3% of a TinyLlama decode step and nothing on Mistral 7B. A decode layer's time is set by the
  device work, not by the launch calls. No behaviour change.
- The unused graph capture/replay wrapper and its CUDA driver bindings are removed. The wrapper also bound
  the driver's graph-instantiate entry point with the wrong signature for CUDA 12; that defect goes with it.

**Session 117** — Qwen3 prefill windows normalize, rotate and attend on the GPU inside the device region

- **Qwen3's per-head Q/K norm, prefill RoPE and attention move into the prefill-window device region.** Until
  now the region ran Qwen3's layer norms, matmuls, SwiGLU and residual adds on the GPU but handed Q, K and V back
  to the host every layer, where each Q and K head was RMS-normalized, rotated and attended, and the attention
  output was uploaded again. The region now normalizes each head on the GPU with the same arithmetic as the CPU
  norm (bit-identical), rotates with the device RoPE kernel, casts K and V straight into the attention KV mirror
  and attends there, as on the LLaMA family. Logits are bit-identical to the region-off path, and greedy output
  is unchanged.
- **A 512-token Qwen3-1.7B window moves 125.9 MB across the bus instead of 653.3 MB**: per layer only the K and V
  rows for the host KV cache, plus the residual once each way. Prompt processing at 512 tokens is about 2x faster
  (1690 against 849 t/s, unpinned, same session); generation is unchanged.
- A Qwen3 file with YaRN-scaled RoPE (no device kernel for that rotation) keeps the per-head norm on the GPU and
  rotates and attends on the host, as before.

**Session 116** — `--gpu-layers auto` keeps room for a 512-token prompt's attention on a model larger than the card

- **The attention key/value mirror is reserved for 512 positions, not 64.** When `--gpu-layers auto`
  decides how many weight layers fit, it now keeps one request's GPU-attention key/value mirror free at
  512 positions on the layers that go to the GPU (and at its starting 64 positions on the others, which
  are allocated but never written). Before, only the starting size was kept free, so on a card the model
  did not fit, any prompt longer than 64 tokens ran out of device memory growing the mirror and moved its
  attention to the CPU.
- **On an 8 GiB card, LLaMA-30B Q4_K_M keeps one layer fewer on the GPU (21 instead of 22), and a
  508-token prompt now runs with no device-memory fallback**, where the previous build moved the prefill
  attention to the CPU. With most of that model's layers on the CPU either way, single wall-time readings
  were about 5% slower; `--gpu-layers` set explicitly still chooses the other side of the trade. Models
  that fit on the card are unchanged: the reserve is far smaller than one of their layers (65 MiB on
  Mistral 7B).
- **The default prefill window no longer takes the mirror's room.** The adaptive `--prefill-batch` width
  is sized from free device memory less the mirror reserve, in local mode and in the `JunoPlayer` facade.
- Longer conversations, and several concurrent requests each with its own mirror, are not reserved for;
  they still fall back to CPU attention and say so once.
- **Fixed: device memory leaked when a request's key/value mirror could not be allocated.** On a card at
  its capacity, a request whose mirror allocation ran out part-way kept the layers it had already
  allocated, so device memory grew with every such request (up to 92 MiB over five requests on
  LLaMA-30B). The allocation is now all or nothing, and the request's attention runs on the CPU as
  before; device memory stays flat across requests.
- **Fixed: a scratch buffer that failed to grow could be reused after it was freed.** The GPU attention
  kernel, the GPU RMS norm and the batched-activation staging grew their scratch by freeing the old
  buffer and allocating a larger one; when that allocation ran out of device memory, the freed buffer
  was kept and could be written by a later call and freed again. A failed growth now leaves the scratch
  empty, and the next call allocates afresh. The generic GPU matrix-vector product (CUDA and ROCm) no
  longer leaks its first buffer when a later one fails to allocate.

**Session 115** — Phi-3 prefill windows rotate and attend on the GPU inside the device region

- **Phi-3's prefill RoPE and attention move into the prefill-window device region.** Until now the region
  ran Phi-3's norms, matmuls, SwiGLU and residual adds on the GPU but handed Q, K and V back to the host
  every layer, rotated and attended there, and took the attention output up again. The fused Q/K/V rows
  are now split on the GPU (a new `split_qkv` kernel, exact copies), rotated with Phi-3's extended RoPE
  (the same kernel the decode region uses, bit-identical to the CPU rotation), cast straight into the
  attention KV mirror and attended there, as on the LLaMA family. Per layer only the K and V rows for the
  host KV cache come back.
- **A 512-token Phi-3.5-mini window moves 415 MB across the bus instead of 1,419 MB** (2,645 MB before the
  region existed), and its prefill breakdown shows no host RoPE, host attention or attention copies.
  In a clock-pinned same-session A/B on a GTX 1080, Phi-3.5-mini prefills a 512-token prompt 1.90x faster
  (719 against 379 tokens/s); generation is unchanged (0.99x, within run-to-run spread).
- **Same logits as before, bit for bit.** Region on against region off gives identical logits on every
  prefill window, continuation window and decode step of the parity test. Positions beyond Phi-3's
  original training context are refused before any GPU work, as on the CPU path.
- **The new kernel is a timed site.** `split_qkv` appears among the `juno.DeviceCompute` sites and in the
  prefill breakdown's device elementwise term.

**Session 114** — The device-resident decode region now runs Phi-3 and Qwen3 layers too

- **`--gpu-residency` reaches the Phi-3 and Qwen3 handlers.** The whole decode layer (norm, Q/K/V
  projection, RoPE, the KV append, attention, output projection, residual adds, FFN norm and SwiGLU FFN)
  now runs on the GPU for Phi-3 and dense Qwen3 models, as it already did for the LLaMA family. On
  Phi-3.5-mini a recording shows 2 uploads and 33 downloads per generated token on 32 layers; on
  Qwen3-1.7B, 2 and 29 on 28 layers. In a clock-pinned same-hour A/B on a GTX 1080, decode with the flag
  on is 1.55x the flag-off rate on Phi-3.5-mini (48.2 against 31.2 tokens/s) and 1.70x on Qwen3-1.7B (63.2
  against 37.3); allocation per generated token falls 13% to 14%.
- **Phi-3's fused tensors are read in place.** Q, K and V, and gate and up, are multiplied straight out of
  the model's fused weight tensors through row views of the packed matrix, with no copy and no new matrix
  kernel.
- **Phi-3's extended RoPE runs on the GPU, bit for bit.** Its per-pair frequency factors and attention
  magnitude scale (about 1.19 on Phi-3.5-mini) cannot be expressed as a frequency table, so a dedicated
  kernel repeats the CPU rotation's float arithmetic step for step; it matches the CPU rotation exactly
  at positions 0 to 4095. Positions beyond the original training context are refused, as on the CPU.
- **Qwen3's per-head Q/K norms run on the GPU.** Each head of q and k is normalized on the device between
  the projection and RoPE. A Qwen3 file with YaRN-scaled RoPE keeps the existing path and says so in the log.
- **Same numbers as the op-at-a-time GPU path.** On each family's layout the layer output is bit-identical
  to the op-at-a-time GPU path at positions 0 to 4095, over multi-layer decodes and across concurrent
  threads. Against the default path, whose norms run on the CPU, greedy output matched token for token on
  Phi-3.5-mini and Qwen3-1.7B (32 tokens in the smoke test, 24 positions in the handler tests).
- **A full card falls back instead of failing.** The region allocates its buffers on first use. When the
  card has filled since the model loaded (three tensor-parallel nodes sharing one GPU), opening a region
  now falls back to the existing path, says so once in the log, and stops trying; before, the request
  failed with an allocation error.

**Session 113** — The device-resident decode region now runs the whole transformer layer on the GPU

- **`--gpu-residency` covers the whole layer.** With GPU attention on (the default on CUDA), the
  decode region no longer stops after attention. It goes on through the output projection, the
  residual add, the FFN RMS norm, the gate and up projections, SwiGLU, the down projection and the
  second residual add, all on the GPU. One download per layer brings back K and V (for the host KV
  cache, which stays the source of truth) and the layer output. The layer output also stays on the
  GPU, so the next layer reads it there: a decoded token uploads its residual row once, not once per
  layer. On TinyLlama a recording shows 2 uploads (the residual row and the LM head's input) and 23
  downloads (22 layers and the logits) per generated token. Before, each layer added round trips for
  the output projection, the gate and up projections and the down projection, plus a copy of the
  attention table. Decode with `--gpu-residency on` is 2.21x the flag-off rate on TinyLlama (121.9
  against 55.2 tokens/s) and 1.72x on Mistral 7B (34.7 against 20.2) on a GTX 1080 (clocks pinned,
  same-hour A/B, medians of three); models the region does not run read the same either way within
  the spread. Allocation per generated token falls 13% to 20%.
- **Same numbers as the op-at-a-time GPU path.** The projections, the norm, SwiGLU and the residual
  adds are the kernels and roundings the default path uses, so the layer output is bit-identical to
  it, checked at positions 0 to 4096, over a 40-token decode through four layers, across concurrent
  threads, and with layers that leave the region after attention, or are never in it, between
  layers that run whole (`ResidentQkvPathTest`).
  On TinyLlama, greedy tokens over a 24-position decode match the flag-off run.
- **Fails over per layer, and says so.** A layer whose output projection, FFN norm or FFN weights are
  not K-quant matrices on the device leaves the region after attention and the next layer uploads its
  input again; the count of such layers is announced once at startup. `--gpu-attention off` keeps the
  region at norm, projection and RoPE, as before.
- **The attention table is written by a kernel.** The 20-byte table the attention launch reads (K
  pointer, V pointer, length) is now written on the device from launch arguments instead of copied up
  from host memory: one fewer upload per layer, whole layer or not.

**Session 112** — The device-resident decode region now appends K/V and runs attention on the GPU

- **`--gpu-residency` reaches attention.** With GPU attention on (the default on CUDA), the decode
  region no longer stops after RoPE. Per layer it casts the new K and V rows to FP16 straight into the
  device KV cache and runs the attention kernel there on the query it just rotated, and K, V and the
  attention output come back in one copy. That copy is the layer's only download. Before, the layer
  downloaded q, k and v, packed K and V to FP16 on the host, copied them up in two synchronous copies,
  then uploaded the query and three small tables and downloaded the attention output: seven
  synchronous copies after the region. Now the region issues two uploads (the residual row and a
  20-byte attention table) and one download, with one host wait. Decode with `--gpu-residency on` is
  14.5% faster than with it off on TinyLlama and 9.6% on Mistral 7B (GTX 1080, clocks pinned, same-hour
  A/B, medians of three); models the region does not run read the same either way.
- **Same numbers as before.** Every kernel is the one the default path runs, fed the same bits, so K, V
  and the attention output are bit-identical to the op-at-a-time path, checked at positions 0 to 4096,
  over a 100-token decode and across concurrent threads (`ResidentQkvPathTest`). On TinyLlama, greedy
  tokens over a 24-position decode match the flag-off run, and a recording shows no host-staged K/V row
  or attention query during decode.
- **The host KV cache stays the source of truth.** The handler writes the returned K and V into its
  host KV cache first and only then marks the row readable in the device copy. The device copy is grown
  before the region runs, so running out of device memory while growing it never happens inside the
  region: as before, the device copy is given up and attention continues on the CPU.
- With `--gpu-attention off`, the region stops after RoPE as before, and the console says once at
  startup that the KV append and attention stay outside it.

**Session 111** — GPU attention streams the keys: no score buffer, 10x to 17x faster on a 2048-token prompt

- **New GPU attention kernel.** Attention on the GPU no longer writes out a full row of scores per query
  and head. The new kernel reads the cached keys and values in tiles through on-chip memory and keeps a
  running maximum, sum and output per query row (an online softmax). Up to 32 rows of a prefill window share
  each tile they read, and a single decode row spreads its keys over the whole block. On a 2048-token prompt
  (GTX 1080, one unpinned reading per model) attention per prefill window fell from 4.5 s to 0.29 s on
  TinyLlama, from 19.3 s to 1.14 s on Mistral 7B and from 19.9 s to 1.97 s on Phi-3.5-mini. Prefill of the
  whole prompt fell from 5.1 s to 0.86 s, 23.2 s to 4.4 s and 24.3 s to 6.3 s.
- **Device memory for attention no longer grows with the context.** The old kernel held
  `rows x heads x context` floats per call: 257 MiB for a 64-token window at 32768 tokens, 544 MiB for a
  2048-token window on TinyLlama. The new one needs only the query and output rows (1 MiB and 32 MiB). The
  prefill window's device footprint, which sizes the default prefill chunk and the memory kept free after
  the weights upload, drops the scores term with it.
- **Closer to exact attention.** Against a double-precision reference over the same FP16 cache, the new
  kernel's error is 1.4x to 5x lower than the old kernel's and than the CPU path's. Greedy output with GPU
  attention on still parts from GPU attention off after enough tokens, as before, at different steps:
  TinyLlama 4 of 6 test prompts identical over 64 tokens (was 3), Qwen3-1.7B 3 of 6 with later divergence,
  Phi-3.5-mini 4 of 6 with earlier divergence (steps 13 and 19, was 37 and 40).
- The kernel takes a per-call attention window (attend over the last N keys only; off by default) for
  sliding-window models. Head widths must be a multiple of 4, up to 256 (every supported model); any other
  width keeps attention on the CPU.
- Covered by the GPU test `GqaAttentionTiledTest`: 2048-token windows, a decode row at 32768 tokens, head
  widths 64 to 256, windows off a tile boundary, the attention window, and a device-scratch check that fails
  on the old kernel.
- **The GPU attention handler test now checks the kernel, not the scalar path's rounding order.** On real
  Phi-3.5-mini and Qwen3-1.7B runs, every kernel launch (prefill window, single decode, multi-stream
  decode) is held to the CPU attention over the same FP16 rows it read: worst row 3.5e-6 relative L2,
  bound 1e-3; one head zeroed reads 0.71 to 0.91. The logits bound against `--gpu-attention off` stays at
  the prefill windows; at the decode sites the difference is the FP16 cache's rounding carried through
  the model, and it is now reported rather than bounded.

**Session 110** — Comparison runs record the GPU clock while each measured request runs

- **The comparison harness samples the GPU during the measured request.** A 2048-token prefill
  window on Mistral 7B (about 21 seconds on the GTX 1080) heats the card from about 60 C to 93 C, and
  the driver's software thermal slowdown holds the SM clock at 1607 MHz, against about 1845 MHz in a
  512-token window. That cost alone accounts for the packed GEMM's 13% slower time per row at 2048,
  and the clock `host.json` records is read once before the run, at idle, so it showed none of it.
  `compare-llama-cpp.sh` now runs `nvidia-smi` every 100 ms while each measured request is in flight
  and records `gpu_clock_in_window` in every result, per lane: median, lowest and highest SM clock over
  samples the driver does not flag idle, the hottest sample, median power, and the clock event
  reasons seen. `INDEX.md` lists them per model, and the raw samples stay beside each result. Covered
  by 18 new `--selftest` checks.

**Session 109** — GPU attention gives the same answer every time; several processes share a GPU safely; an out-of-memory request fails instead of hanging

- **Fixed: a race in the GPU attention kernel.** Each attention block reduces twice through one
  on-chip array (the softmax maximum, then the sum of exponents), with no barrier between the two. A
  warp that finished early could overwrite the maximum before a slower warp had read it, and that warp's
  part of the softmax was then scaled by the wrong value. It was rare per block but showed in long
  prompts: on a GPU prefill window, two identical greedy requests in one process gave different text in
  2 to 3 of 10 requests (TinyLlama, 512-token prompt, 512 tokens, first difference at token 24 to
  94). The kernel now waits until every thread has read a reduced value before the array is written
  again. With the fix, 10 of 10 identical requests give identical text; prefill with GPU attention off
  and token-by-token prefill were never affected. Decode uses the same kernel and gets the same barrier.
- Covered by the GPU test `GqaAttentionReproducibilityTest`: a 512-row prefill window launched 100
  times gives bit-identical output on every launch (it failed at launch 46 before the fix) and matches
  the CPU reference.
- **Fixed: several processes on one GPU could fail a request after loading.** A tensor-parallel
  cluster on one machine runs three node processes on the same card, and each stops uploading weights
  when the free memory reaches its own reserve, so together they leave one reserve between them. Since
  the reserve shrank to a prefill window, the small buffer a single-token matmul allocates on first use
  could find nothing left, and the request failed with `cudaMalloc failed` (Phi-3.5-mini, 2 of 4 runs).
  The buffer is now allocated with the weights during the upload, so generation allocates nothing for it.
  If a resident-weight matmul still runs out of device memory, it runs on the CPU from the quantized
  weights instead of failing the request, and the log says so once. Phi-3.5-mini tensor-parallel: 4 of 4
  runs pass.
- Covered by the GPU test `GemvScratchHeldAtUploadTest` (packed, FP16 and FP32 weights: matrix-vector
  products after the upload leave device memory as the upload left it) and `DeviceMatVecFallbackTest`.
- **Fixed: a request that ran out of Java heap never got an answer.** Generation caught exceptions but
  not errors, so an `OutOfMemoryError` left the request open and the client waited until its own timeout;
  on the `continuous` schedule the engine thread itself stopped, and every later request waited too. Every
  dispatch path now ends the request with the error (HTTP 500, or a closed stream) and keeps serving. A
  2,056-token prompt on Phi-3.5-mini with a 6 GiB heap now fails in under 5 seconds instead of hanging.
  Covered by `RequestSchedulerErrorTest` (single, batched and continuous dispatch).
- **Prompt encoding is recorded.** Each request's tokenization is a JFR event, `juno.PromptEncode`
  (characters, tokens, duration), summed by the metrics extractor as `juno.PromptEncode.count` and
  `.total_ms`. On SentencePiece vocabularies encoding grows with the square of the prompt, about 260 ms at
  2,048 tokens, and it runs before the first forward pass. The comparison harness now subtracts it before
  checking that a request's spans account for its time, so long prompts are no longer withheld as clock
  errors. Covered by `PromptEncodeEventTest` and `JfrMetricsExtractorPromptEncodeTest`.

**Session 108** — `--gpu-layers auto` keeps a prefill window free, not a weight matrix

- **Smaller reserve.** With prefill multiplying packed weights directly, `auto` no longer keeps a whole
  FP16 weight matrix free after the upload. It keeps the narrowest prefill window (64 rows) with a 40%
  margin, the key/value mirror at its starting size, and 64 MiB for memory the driver reports free but
  will not hand out (44 to 54 MiB measured on a GTX 1080 with the card full). The weight matrix is still
  reserved when the packed prefill kernel cannot load. A 30B Llama on an 8 GiB card keeps 197 MiB free
  instead of 416 MiB and holds 23 layers on the GPU instead of 22; models that fit whole are unchanged.
- **Prefill window sized from what it really costs.** The default `--prefill-batch` on a GPU with the
  `static` schedule (local mode and `JunoPlayer`) is now the widest window whose device footprint (the
  window's buffers, its attention scores and its 8-bit copy, added up over every in-process node) fits
  half of the free memory. It used to divide by a fixed 64 KiB a token, the host-staged figure, while a
  window on the device costs 114 to 412 KB a row before attention scores, so on a nearly full card it
  could pick a window that did not fit. On the sweep models the window is now 2,601 to 5,213 rows, still
  one window for every prompt up to 2,048 tokens.
- Covered by `PrefillWindowFootprintTest`, `DeviceScratchBudgetTest`, `PrefillBatchOptionsTest`,
  `PrefillChunkDefaultsTest` and the GPU test `PrefillReserveDeviceTest`, which holds the footprint equal to
  what a window allocates and runs a wide window in exactly what the reserve guarantees, where the
  FP16-expansion route runs out of memory.

**Session 107** — Prefill multiplies packed K-quant weights directly

- **No FP16 copy of the weights during prefill.** On CUDA with packed weights (`--mmq on|auto`, the
  default), a prefill window wider than 8 rows used to expand each Q4_K, Q5_K or Q6_K matrix to FP16 on the
  device and multiply it with an FP16 GEMM. It now runs a tiled integer kernel over the still-packed weights:
  the window is rounded to 8-bit activations once per matmul, as decode already does for every token, and
  each block of 64 weight rows is unpacked in on-chip memory and multiplied with 4-way integer dot products.
  Both prefill paths take it, the window staged from the host and the device-resident prefill region; the
  JFR compute site is `gemm_kquant`. `--mmq off` keeps FP16 weights and the FP16 GEMM. If the kernel cannot
  load, Juno says so once and falls back to the FP16 expansion.
- **Accuracy.** The kernel's output equals the decode kernel's integer products to within float
  accumulation order, for all three formats at window widths 1 to 741. Against an FP32 reference its mean
  relative error is 0.37%, the decode kernel's own figure; the FP16 route's is 0.026%.

**Session 106** — Long-prompt prefill checked end to end on both schedules

- **Where GPU prefill stands now.** Pinned comparison sweeps against the reference engine put Juno's
  prompt processing at a 512-token prompt at 0.254x (TinyLlama), 0.281x (Qwen2.5-3B), 0.146x (Phi-3.5-mini)
  and 0.285x (Mistral 7B), against 0.011x to 0.098x on 2026-09-30. In a pinned same-hour comparison with the
  build of that date, Juno's own prefill rose 2.96x to 13.91x and generation read 0.994x to 1.361x, the top
  figure on Phi-3.5-mini, whose decode now runs the GPU attention kernel.

- **A smoke test for long prompts.** `scripts/performance-tests/smoke-long-prompt-prefill.sh` sends 128-, 512-
  and 2048-token prompts (calibrated against the server's own `usage.prompt_tokens`, and capped to fit a
  shorter context) to `/v1/chat/completions` on TinyLlama and Mistral 7B, on the `static` and `continuous`
  schedules. Each request must answer, report the prompt length it was given, and stream exactly the text it
  returns unstreamed; time to first token is recorded. With `--baseline-jar` every greedy answer must also
  match an earlier build's. Against the build from before the prefill work began, all 12 greedy answers were
  identical, and time to first token on the `static` schedule fell 2.7x to 4.6x at 128 and 512 tokens
  (TinyLlama, 512 tokens: 2,072 to 655 ms; Mistral 7B: 7,584 to 2,839 ms) and 1.6x to 2.0x at about 2,048.
- **`ModelLiveRunnerIT` prefills a 512-token prompt in-process.** The new check runs the prompt as one
  batched window on `static`, in 32-token chunks on `continuous`, and one token at a time, on the GPU when
  one is present, and requires the same first greedy token from all three. On TinyLlama, Qwen2.5-3B,
  Phi-3.5-mini and Mistral 7B all 16 generated tokens agreed.
- **`./juno test` runs its checks again.** Since the coordinator executable replaced the old
  integration runner, the command had started the coordinator instead and always exited 1 without
  `JUNO_NODE_ADDRESSES`. It now runs `ModelLiveRunner` from `juno-master.jar`: nine checks (pipeline-parallel
  1-6, tensor-parallel 7-8, the in-process long-prompt prefill 9), one `PASS`/`FAIL` line each, exit 0 only
  when all pass. The checks live in one class, `ModelLiveChecks`, which `ModelLiveRunnerIT` runs as well, so
  the command and the integration test cannot drift apart. `--pType pipeline|tensor` limits the cluster
  checks; an unsupported architecture exits 1 with the loader's error.
- **Forked test nodes size their heap from the model.** `ClusterHarness` used a fixed 4 GB node heap when
  no `-Djuno.node.heap` was given, which a tensor-parallel Mistral 7B node outgrew. It now derives the heap
  the way the launchers do (1.5 times the model file plus 2 GB, 4 to 48 GB), so `ModelLiveRunnerIT` runs a
  7B model without extra flags.
- **Smoke scripts are named for what they check.** The consistency smoke script is now
  `scripts/performance-tests/smoke-consistency.sh`; its checks are unchanged.
- **Vision and LoRA unchanged.** Against the same earlier build, moondream2 vision latency read 0.995x and
  decode 1.013x with byte-identical captions, and LoRA train-qa read 1.00x train time and 0.978x playback
  with the same final loss.

**Session 105** — The prefill window default reviewed on every surface

- **The `JunoPlayer` facade sizes its prefill window like local mode.** On a GPU with the `static`
  schedule, an embedder that does not set `.prefillBatch(N)` now gets a window covering the whole
  prompt when free VRAM allows, instead of a fixed 32 tokens. A 512-token TinyLlama prefill through
  the same in-process three-shard pipeline took 575 ms against 1,433 ms at 32.
- **One resolver for every entry point.** `PrefillChunkDefaults` decides the default chunk size for
  local mode, the facade, the cluster REPL, the standalone coordinator and `juno lora`. Every surface
  that keeps 32 does so on a measurement: on CPU a wider window does not change prefill time; under
  `--schedule continuous` 32 gives concurrent requests the lowest time to first token; cluster nodes
  prefill one token per call, so the size does not change the work; and the LoRA handler's prefill
  does not speed up with window width.
- **`juno cluster --prefill-batch N` is accepted.** The cluster launchers (`run.sh` and `run.bat`)
  rejected the flag as unknown although the engine reads it; they now pass it through, as
  `JUNO_PREFILL_BATCH` already did. Launcher help no longer states a fixed default of 32 for local mode.

**Session 104** — A prefill window's residual stays on the GPU from layer to layer

- **One upload and one download per window.** On CUDA, the prefill-window device region now keeps the
  window's residual stream on the device across layers instead of uploading it at every layer and
  downloading it after each one. Per layer only the K and V rows the host KV cache keeps cross the bus.
  Bytes moved per 512-token window fell from 207 to 31 MB on TinyLlama, 339 to 45 MB on Qwen2.5-3B and
  670 to 150 MB on Mistral 7B (1,809 to 1,419 MB on Phi-3.5-mini, whose RoPE and attention stay on the
  host). In a pinned same-hour comparison at a 512-token prompt, TinyLlama prefill rose from 959.5 to
  1029.4 t/s (1.073x) and Mistral 7B from 194.6 to 204.2 t/s (1.049x); generation read 0.997x and 0.993x. Logits remain bit-identical to the host window path.
- **Out of device memory inside a layer is still recoverable.** A layer whose input exists only on the
  device copies it aside on the device before updating the residual, so the layer can be redone on the
  host path from the same input, as before.
- **Batched matmul into the caller's buffer.** `MatVec.sgemmInto(A, X, Y)` writes a batched product into
  rows the caller owns, bit-identical to `sgemm`, which now allocates and delegates to it on the CPU and
  CUDA backends. Backends that do not implement it get a correct default. The transformer handlers'
  window projections use it, so a matmul no longer allocates a result batch and copies it out.

**Session 103** — A prefill window's layer runs on the GPU, not between GPU matmuls

- **The prefill window stays on the device across a layer.** On CUDA, a prefill window of more than
  eight positions now runs each transformer layer as one device region: the window is uploaded once
  per layer, and the RMS norms, the FP16 cast of every matmul input, the matmuls, the Q/K/V bias adds,
  SwiGLU and both residual adds run on the GPU with the activations kept there. Before, every matmul
  uploaded its input and downloaded its result, and the norms, SwiGLU (single-threaded) and residual
  adds ran on the CPU in between: host SwiGLU alone was 28% to 45% of a 512-token prefill. On the LLaMA
  family and Qwen2 the region also rotates Q and K (adjacent and split-half pairing) and runs attention,
  casting the window's K and V rows straight into the attention cache on the device; Phi-3 and Qwen3 keep
  RoPE and attention on the host between the region's two halves. In a pinned same-hour comparison
  at a 512-token prompt, TinyLlama prefill rose from 240 to 936 t/s (3.90x) and Mistral 7B from 68.4 to
  191.8 t/s (2.81x); generation read 1.02x and 1.00x.
- **Same logits, bit for bit.** Every operation in the region reproduces the host window path's
  arithmetic: the matmuls see the same FP16 bits, the RMS norm sums in the host loop's order, and SwiGLU
  and the adds round step by step as the host does. On TinyLlama, Qwen2.5-3B, Phi-3.5-mini and
  Qwen3-1.7B the logits after a prefill, a continued prefill and the decode steps that follow equal the
  host path's exactly, and 64 greedy tokens matched on all six test prompts on TinyLlama and Mistral 7B.
- **The attention cache is written once per layer per window.** Every prefill window path now copies
  its K and V rows to the device attention cache as one transfer per tensor instead of one per position
  (22,528 copies per 512-token TinyLlama window before), and the device region writes them without a
  copy at all. A cache growth that ran out of device memory for the second of its two buffers no longer
  leaks the first.
- **Off switch and accounting.** `-DJUNO_PREFILL_REGION=off` keeps every window on the previous path,
  for comparison; cluster launchers forward it. The region's work is recorded as `juno.WindowStep`
  `device_layer` spans with `juno.DeviceCompute` sites per operation, and `prefill-breakdown.sh` splits
  it out.

**Session 102** — A prefill window is now accounted for end to end in a recording

- **Every part of a prefill window has a span.** `juno.WindowStep` covers the window work no per-op
  event covered: the embedding lookup, each projection call (the matmul with the copy of its result
  into the layer workspace), bias adds, the KV write to the host cache and the device mirror, and the
  final norm with the LM head. The Phi-3 and Qwen3 window paths now emit the same `juno.RmsNorm`,
  `juno.Rope`, `juno.Attention`, `juno.ResidualAdd` and `juno.SwiGlu` events as the LLaMA-family path;
  before, they recorded only the forward pass as a whole. `juno.MatVec` records the call's batch width,
  so matmul time splits into prefill and decode.
- **A per-term prefill breakdown from one command.** `scripts/performance-tests/prefill-breakdown.sh`
  reads a `compare-llama-cpp.sh --device-spans` run and splits prefill time into terms that do not
  overlap (the GEMM kernel, dequantization, copies and host packing apart from the rest of each
  projection; the attention kernel; host SwiGLU, norms, RoPE and residual adds; the KV write), and
  reports what no span covers. On the four sweep models at 512 tokens that remainder is under 2% of
  the window, where it was 7% to 45% before.

**Session 101** — Phi-3.5 ends its turns again, GPU kernels can be timed on their own, and the CPU comparison runs both engines on the same thread count

- **Phi-3.5 rotates short sequences with the short RoPE factors.** A Phi-3 model whose file carries
  both LongRoPE factor sets chose between them by its trained context length (131,072 on
  Phi-3.5-mini), so every request was rotated with the long-context factors. The model then rarely
  ended its turn: the probability of `<|end|>` after a finished one-line answer was 0.50, and about
  half of sampled console replies ran on to the token limit. It now uses the short factors, which put
  that probability at 0.99, and a sequence that reaches the original training context (4,096 tokens on
  Phi-3.5-mini) fails with an error naming the limit instead of continuing on factors it did not
  start with. Juno has no per-session context setting, so a Phi-3.5 sequence never starts on the long
  factors. This applies on every Phi-3 path: CPU and GPU, batched prefill, and LoRA training.
- **GPU kernels have their own recording event.** `juno.DeviceCompute` totals the device kernels per
  site and phase: the tiled FP16 GEMM, the batched FP16 GEMV for two- to eight-row windows, the FP32
  BLAS GEMM, the attention kernel, and the packed decode GEMV (counted, untimed). The host FP16 packing
  of each activation window is now its own `juno.DeviceStaging` site under a `HOST` direction, kept out
  of the bytes that cross the bus. With the copy and dequantization totals, every GPU term of a prefill
  window is named rather than left inside the matmul span. Off by default like the other two;
  `compare-llama-cpp.sh --device-spans` turns it on and adds prefill kernel time, per site, to every
  result. With it off, a same-hour pinned comparison against the build without it reads 0.994x and
  1.016x prefill, and 1.011x and 0.996x generation, on TinyLlama and Mistral 7B.
- **The comparison harness matches the reference tool's thread count.** `compare-llama-cpp.sh` sets the
  common fork-join pool's parallelism to `--threads` minus one, since the calling thread joins the work,
  so Juno's CPU kernels run on the same thread count the reference tool is given. `host.json` records
  `juno_threads`, and the index states whether the counts match. At the default `--threads` (the
  processor count) this equals what the JVM already did; the old index note gave Juno one thread too
  few. A pinned CPU sweep taken with it is the new CPU reference: Juno reads 0.092x to 0.121x of the
  reference tool's generation and 0.049x to 0.103x of its prompt processing.

**Session 100** — The GPU attention kernel reaches the Phi-3 and Qwen3 handlers, and every launch that cannot use it says so

- **Phi-3 and Qwen3 run attention on the GPU.** The GPU-resident attention kernel behind
  `--gpu-attention` (default `auto`, which requests it whenever CUDA is present) was wired only into
  the LLaMA-family handler; the Phi-3 and Qwen3 handlers read the default and ran scalar CPU attention
  anyway. Both now run the kernel at all three attention call sites (prefill window, single-token
  decode, multi-stream decode) through a shared `GpuAttentionMirror`, with the same fallbacks as the
  LLaMA-family path: the host KV cache is always written first, and running out of device memory moves
  the request back to CPU attention without losing history. In a pinned same-build comparison,
  prefill rose 6.55x on Phi-3.5-mini (13.7 to 89.7 t/s) and 6.10x on Qwen3-1.7B (28.8 to 175.6 t/s) at
  a 512-token prompt, and 2.20x and 2.16x at 128; generation rose 1.33x and 1.10x. Phi-3.5-mini's
  prefill no longer collapses with prompt length: it reads 98 t/s at 128 tokens and 90 at 512, where it
  read 45 and 14. Logits stay
  within 0.015 relative L2 of `off` at every call site, and the first generated token matched on every
  test prompt; greedy output can part from `off` after 20 or more tokens, as it already could on the
  LLaMA family (from token 8 there). `off` remains the bit-identical CPU-parity baseline.
- **No launch drops the kernel silently.** Every handler reports whether it runs the kernel
  (`ForwardPassHandler.gpuAttentionActive()`). The Phi-2 and Qwen3-MoE handlers compute every matmul
  and attention on the CPU on any backend, so `--gpu-attention` and `--gpu-layers` do not reach them;
  a GPU launch of either now prints a startup warning saying so (this includes moondream2, whose text
  backbone is Phi-2). A backend other than CUDA, and an explicit `--gpu-attention on` with the CPU
  backend, warn the same way. LoRA training and `--lora-play` keep attention on the CPU on every
  architecture; the notice saying so was raised only for the LLaMA family and now covers Phi-3, Qwen2
  and Qwen3 as well.
- **Corrected documentation of the default.** The performance notes gave `--gpu-attention`'s default
  as off; it has been `auto` since 2026-09-17, so every default-flag GPU run of a LLaMA-family model
  since then ran the kernel.

**Session 99** — GPU copies and weight dequantization can be read on their own, and the first benchmark recording no longer slows the request it measures

- **Two new recording events break the matmul span apart.** `juno.DeviceStaging` totals every
  host-device copy (bytes and measured time per direction, per phase and per copy site) and
  `juno.WeightDequant` every weight dequantization (per format, on the device per batched K-quant
  matmul or on the host at load). Asynchronous copies are timed on the device between two stream
  events, because a host clock only sees them being queued; the GPU backends gained the stream-event
  calls for both vendors. Both are off in `juno-perf.jfc`, since counting every copy costs about 6% of
  a TinyLlama prefill window; `compare-llama-cpp.sh --device-spans` turns them on and adds the staged
  bytes to every result. With them off, a same-hour pinned comparison against the build without them
  reads 0.999x to 1.000x prefill and 0.998x to 1.000x generation.
- **The comparison harness warms up under a recording.** Starting the first recording in a process
  deoptimized code compiled during the warmup, inside the measured request: the first two of 22
  TinyLlama layers ran two to three times slower. The last warmup now runs under a discarded
  recording with the measurement settings, which raised TinyLlama prefill readings by about 3% on an
  unchanged build.

**Session 98** — Benchmark readings no longer depend on which CPU core a span started on, and engines launched by the performance scripts no longer leave processes behind

- **Recorded durations are checked against the request that contains them, and read off a clock the
  kernel trusts.** On a host whose kernel has rejected the CPU timestamp counter, the JVM still stamps
  flight-recorder events with it. On the reference host CPU0's counter reads 633 ms ahead of the other
  cores, so a span that crossed CPU0 read 633 ms short or long: single prefill repetitions four to five
  times too fast, prefill spans longer than their request, generation spans misread both ways, and
  633 ms "collection pauses" that cost nothing. The comparison and vision harnesses now make the
  recorder read the operating-system clock whenever the kernel clocksource is not `tsc`
  (`PERF_JFR_OS_CLOCK=auto`, recorded in `host.json` and the index), and withhold any repetition whose
  spans do not account for its own latency or whose prefill did not start at position 0. Same-hour
  check on TinyLlama: 1 of 24 repetitions misread with the default clock, 0 of 24 with the
  operating-system clock; generation measured under the recorder reads 3.9% lower, prefill unchanged.
  Applied to the four comparison sweeps of 2026-09-27, the check withholds 23 of 156 repetitions; no
  reference median moves by more than 2.2%. `docs/howto.md` says how to get correct durations from
  `./juno --jfr` on such a host.
- **Two new prefill metrics.** `juno.PrefillBatch.tokens` and `juno.PrefillBatch.min_start_position`
  (-1 when there was no prefill window) report how much of the prompt the recorded prefill covered and
  where it started, written on every run.
- **Performance scripts reap the engine's stdin keepalive.** Ten scripts kept the console open with a
  shell loop that nothing ever reaped, so every engine launch left a sleeping shell behind, enough to
  make "is a sweep still running" checks return false positives. They now share one named-pipe helper in
  `perf-lib.sh`, checked by `selftest-engine-stdin.sh`; a full run of each leaves no shell, pipe or
  engine behind, and an engine whose script dies without stopping it now exits instead of running on.
  The comparison harness also stops discarding its own warnings after its first engine stop.
- **A refused model file says why in one line, and says the right why.** Files whose architecture
  Juno has no verified handler for (qwen35, gemma4, mistral3, minimax-m2 among those on hand) mostly
  also declare a pre-tokenizer split Juno has not implemented, and local mode had begun refusing them
  for the split, since the tokenizer loaded first, and as a stack trace. Every entry point (local,
  cluster and LoRA modes, the standalone coordinator, the `JunoPlayer` and `LoraTrainer` embedding
  API) now checks the architecture before reading anything else, and the console reports either
  refusal as one `ERROR:` line with exit status 1. Cluster mode now refuses before starting any node.

**Session 97** — GPU device memory no longer grows with every request, GPU prefill is faster, and two failures now say what they are

- **A GPU server's device memory now stays flat across requests.** The server runs every request on
  a new thread, and the GPU matrix-vector backend, the GPU attention path and the round-trip GPU norm
  kept their device scratch (staging buffers, a whole dequantized weight matrix for batched prefill,
  and a CUDA stream) per thread, so every request allocated a fresh set that was never released.
  Measured in local mode with three in-process nodes, GPU memory after each of 8 requests:
  TinyLlama 938 MiB after every request, with and without `--gpu-residency`; Mistral-7B 4604 MiB
  (4608 with the flag); LLaMA-30B, which fills the card, settles within a few requests and then holds
  (7768 MiB without the flag, 7784 with it, over 16 requests). Before, it grew by about 23 MiB per
  request on TinyLlama and 114 MiB per request on Mistral-7B, which on an 8 GiB card ran a Mistral-7B
  server out of device memory after a few dozen requests. The GPU residency smoke test now fails a
  server whose memory grows by more than 8 MiB per request over the second half of its requests, in
  either mode.
- **GPU prefill is 7% to 26% faster.** Moving the scratch exposed a cost the old code had paid
  intermittently: the loop converting a prefill window to FP16 before each batched matmul sat inside a
  large method that the JIT recompiles whenever a rarely taken branch runs, and the rest of that call
  then ran the loop in the interpreter (17 to 38 ms instead of about 1 ms per matmul). The loop is now
  a method of its own. Same-hour comparison against the previous build, prefill medians of three:
  TinyLlama 181 to 229 tokens per second, Qwen2.5-3B 83 to 90, Mistral-7B 61 to 65; generation is
  unchanged within noise, and LoRA training and playback pass their gates (training 0.91 of the
  baseline's time, playback 1.08x). GPU prefill figures from before this change are not comparable.
- **Faster performance checks, same checks.** The GPU residency smoke test generates the full output
  only on its first and last request per mode (which must match); the requests between, which exist
  for the per-request memory reading, generate 8 tokens (`--mem-n-gen`) and must reproduce the first
  request's opening. The comparison harness takes `--juno-jar PATH` to measure another build from the
  same checkout without publishing it, for same-hour comparisons of two builds.
- **Pinned clocks and named builds for performance gates.** The comparison harness takes
  `--pin-clocks` (performance governor, turbo off, GPU clock locked where the driver allows; restored
  on exit) and records in every run the Juno commit, the jar's hash, the JDK build, the JVM flags, the
  GPU driver and the reference tool's build. The Juno heap is now fixed per model (initial size equal
  to the maximum), so absolute figures from before this change are not comparable with those after it.
- **How**: the matrix-vector backend's scratch and stream now belong to the backend instance; every
  use was already serialized by the GPU context's lock and waits for its stream before releasing it,
  so one set serves every caller. The attention path and the round-trip norm run outside that lock, so
  their scratch comes from a small pool sized by how many callers run at once (`DeviceScratchPool`).
  The same change is made to the ROCm backend (not yet exercised on AMD hardware).
- **Tests**: new GPU tests drive every scratch-backed call from 50 short-lived threads and assert the
  scratch stays at one set, check device-wide free memory across 60 such threads, check that
  releasing returns the memory, and check four concurrent callers get bit-identical results. They
  failed on the previous code (device-wide: 42 MiB and 76 MiB taken by 60 threads).

- **The documented live-model integration command runs its test again.** `mvn verify -pl juno-master
  -Pintegration -DMODELS=...` reported success while running no test at all: the profile's empty
  exclusion list was merged with the default one, which excludes the very test the profile exists to
  run. It now runs `ModelLiveRunnerIT` (TinyLlama passes); the default `verify` still runs exactly the
  20 stub cluster tests. The `gpu` profile had the same defect and now runs `GpuForwardPassIT`.
- **The GPU-against-CPU integration test checks agreement the way it can be trusted.** Once it ran
  again, `GpuForwardPassIT` failed 2 of 4 on a fixed tolerance of 0.03 per value, which a correct GPU
  path cannot meet on hidden-state values above 100. It now compares relative error and cosine
  similarity of the hidden state, the top-1 and top-5 tokens and relative error of the logits, and a
  16-token greedy decode over the whole model that must match the CPU exactly. Every bound sits
  between the measured value and a deliberately introduced fault. It passes on TinyLlama and
  Mistral-7B, whose greedy output is identical on GPU and CPU. It reads the model's shapes from the
  file instead of assuming TinyLlama.
- **A tensor-parallel node that cannot load its model now says why.** A node that ran out of JVM heap
  while loading reached the coordinator only as `UNKNOWN: Application error processing RPC`, because the
  error was not an exception the node reported. It is now reported like any failed load, naming the
  node, its layers, the model file and the cause, for example `java.lang.OutOfMemoryError: Java heap
  space` on Mistral-7B with three tensor-parallel nodes, each of which loads the whole model; and a node
  that still answers with a bare error status is named by index and address.

**Session 96** — The decode activation can stay on the GPU from the norm through the Q/K/V projection and RoPE (`--gpu-residency`, off by default)

- **One residency region per layer at decode.** With `--gpu-residency on`, each layer of
  single-sequence decode uploads the residual row once, runs RMS norm, the Q/K/V projection and RoPE
  on one GPU stream, and downloads q, k and v together: one wait, as the default path already pays for
  its projection, with the host norm and the host rotation moved inside it. The projection and
  rotation kernels are the ones the default path runs; the region is bit-identical to the GPU
  operation-at-a-time path in every test, and against the default path only the norm's summation
  order differs (GPU against CPU).
- **Measured: 4% to 5% faster generation where it runs, unchanged where it does not.** TinyLlama
  generation went from 71.5 to 75.4 tokens per second and Mistral-7B from 23.4 to 24.2, medians of
  three. Greedy output matched the flag-off run token for token over 32 tokens on TinyLlama,
  Mistral-7B and LLaMA-30B. LoRA training and playback are unchanged with the flag set.
- **Where it cannot run, it says so once and keeps the existing path**: Qwen2 and Qwen2.5 (the
  split-half rotation layout and the Q/K/V biases have no device counterpart yet), the Phi and Qwen3
  handlers, LoRA training and `--lora-play` (adapters are applied to Q/K/V on the host), a non-CUDA
  backend, and any layer whose projections are not K-quant matrices on the device - so a model only
  partly on the GPU runs the region on the layers that are. Prefill windows and batched decode keep
  the existing path. Cluster nodes receive the setting; pipeline and tensor clusters answer with
  exactly local mode's output.
- **The region keeps no device memory per request.** Its device buffers come from a pool sized by
  concurrent calls, not by threads, because the server runs every request on a new thread: memory
  tied to a finished thread would never be used again.
- **New smoke test: `scripts/performance-tests/smoke-gpu-residency.sh`** - on against off on real
  models (greedy output, activation notice, per-request GPU memory), then pipeline and tensor clusters.

**Session 95** — Qwen models now rotate positions in the layout their weights were converted for, the CPU rotation stops recomputing its angles, and `min_tokens` holds against every way the model can end its own turn

- **The CPU rotary embedding computes each angle once instead of 792 times per token.** The angle of a
  rotated pair depends only on the position and the pair index, but the scalar rotation evaluated a
  power, a cosine and a sine for every pair of every head of every layer on every call. It now reads
  them from a per-position table (`RopeTable`) built with exactly the same expressions, so every
  output is bit-identical, checked against a verbatim copy of the old code across head sizes 64, 96
  and 128, bases 1e4, 5e5 and 1e6, and positions up to 32767. The table fills lazily in blocks,
  publishes each block whole so readers take no lock, allocates nothing per call, and is shared by
  every model with the same head size and base.
- **GPU generation is 12% to 26% faster on the models that use it, prefill 22% to 35%.** With every
  matrix product on the GPU, the CPU rotation had been 8% to 11% of each generated token's forward
  pass and 18% to 23% of a 128-token prefill; it is now under 1% of either. TinyLlama generation went
  from 56.8 to 71.5 tokens per second, Mistral-7B from 20.0 to 23.4, Qwen2.5-3B from 27.8 to 31.1.
  Phi-3.5, which rotates on its own path, is unchanged, and so is CPU inference, where the rotation
  was never a visible share. LoRA training is 7% faster end to end on the benchmark scenario, and
  playback 7.5%.
- **New benchmark references.** The GPU and CPU comparison sweeps were re-taken and are the
  references from here on; the previous ones are kept and marked superseded.

- **Qwen2, Qwen2.5, Qwen3 and Qwen3-MoE were served with the wrong RoPE pair layout.** Rotary
  position embedding rotates pairs of dimensions, either adjacent ones or the two halves of each
  head, and the right choice is fixed by how the file's Q/K weight rows were laid out at
  conversion. LLaMA-family files are converted for adjacent pairs; Qwen files are not permuted and
  need the split-half layout, but Juno applied adjacent pairs to them. The wrong layout does not
  fail: short factual prompts still came out right, which is how it went unnoticed. Measured as
  teacher-forced perplexity over a 700-token English text, Qwen2.5-3B was 169 under the old layout
  and 1.17 under the correct one, Qwen3-1.7B 526 and 4.05. TinyLlama, the control, is 5.27 under
  adjacent pairs and 7618 under split-half, so the method discriminates in both directions.
- **Generated text changes for every Qwen model; nothing else does.** The layout is chosen per
  architecture at load (`RopePairing`), never by a flag, since a switch that selects a known-wrong
  geometry would be a silent-quality hazard. Throughput is unchanged: the arithmetic per pair is the
  same. LLaMA, Mistral, TinyLlama, Phi and the vision backbones are untouched.
- **LoRA training on Qwen models uses the same layout forward and backward.** The Qwen2 training
  handler, the Qwen3 one, and the YaRN path all rotate and un-rotate in the corrected layout, so an
  adapter trains against the geometry it will be played back with. No Qwen adapter was trained
  before this change on the reference host, so none needs retraining; an adapter trained elsewhere
  on a Qwen model with an earlier release was trained against the wrong layout and should be
  retrained.
- **A perplexity ceiling per model now guards the layout.** `RopePairingPerplexityLiveTest` runs
  the production loader over 128 tokens of the same text on TinyLlama, Qwen2.5-3B and Qwen3-1.7B
  whenever the files are present; the full two-layout comparison runs on request.

- **A minimum token count could be cut short by a chat turn marker.** Generation stops on a
  vocabulary's turn markers (by token id) and on role headers in the decoded text, as well as on
  end-of-sequence, but the minimum held back only end-of-sequence. A request asking for 64 tokens
  could end at 3 on `<|im_start|>`, `<|end|>`, `<|endoftext|>`, or a `<|user|>` spelled out in
  text. The benchmark prompt never triggered it, so no published figure moved.
- **Below the minimum the model's own end signals are now all held back.** `MinTokenFloor` masks
  end-of-sequence and the vocabulary's turn-marker ids together, and yields only when nothing else
  is legal, as before. A role header or turn marker that appears in the decoded text below the
  minimum no longer ends the request; it is returned as ordinary text, not dropped, and it is never
  treated as a stop later. The same rule applies on all three generation paths: single request,
  static batch, and the continuous engine.
- **A stop the caller asked for still ends the request below its minimum**, by id or as a stop
  string, as the published contract has always said; a turn marker the caller names explicitly is
  therefore not held back. Both API contract files, the SDK javadoc, `docs/howto.md` and the
  comparison harness help now describe the rule as it is.

**Session 94** — Activations can stay on the GPU between operations, and removing the round trip between two of them halves their cost

- **A device-resident activation path now exists.** `ResidentChain` is a residency region - one GPU
  stream and the activation buffers allocated on it - and `ResidentActivation` is one such buffer.
  Data crosses between host and device in exactly two places: an upload where it enters the region
  and a materialize where it leaves, the only point the host waits for the device and sees its
  results. Operations in between work on device memory only. Closing a region frees every buffer on
  it, so a region cannot leak one; the tests assert that device memory returns exactly to where it
  started after every allocate-and-close cycle, and that the same query does see the allocation,
  so the check can fail.
- **Two operations run on it: RMS norm and a new GPU RoPE.** `CudaRmsNorm.normalizeResident` reads
  one resident buffer and writes another, with the layer's norm weight uploaded once instead of on
  every call. `CudaRope` rotates a resident buffer in place with a new kernel that computes the
  angle, sine and cosine in double and rounds each step of the rotation separately, exactly as the
  CPU path does - it is bit-identical to the CPU rotation in every parity test, including at
  position 30000, where a single-precision angle would already be off by about 2e-3 radians.
- **Measured: keeping the activation on the device between two operations halves their cost.** On a
  GTX 1080 at hidden size 2048, RMS norm then RoPE costs 0.51 of the op-at-a-time path at decode
  width and 0.55 at prefill width, with weights on the device in both, so the difference is the host
  round trip alone. Against the scalar CPU path the resident chain is 3.65 times faster at decode
  and 15.9 times at prefill, but that ratio mostly measures the CPU RoPE rather than residency: the
  CPU norm alone is still about five times cheaper than the resident chain at decode width.
- **The scalar RoPE turns out to be a tenth of GPU decode and nearly a quarter of GPU prefill.** In
  the standing GPU sweep, where every matrix product already runs on the GPU, RoPE on the CPU is
  8% to 11% of forward-pass time during generation and 23% during a 128-token prefill. It recomputes a
  power, a cosine and a sine for every rotated pair of every head of every layer, although the angle
  depends only on the position and the pair. Nothing changes here yet: the new kernel and a
  once-per-position CPU angle cache are both ways to remove it.
- **Kernel launches on the resident path allocate nothing.** A parameter block is built once per
  thread and rewritten in place, and the driver is called with its exact signature instead of through
  argument boxing, which stops being negligible once a launch is most of what a small operation costs.
- **Two uploads in a row can no longer corrupt each other.** Both go through one pinned host buffer,
  so an upload now waits for the previous transfer out of it if that one may still be running. The
  race only shows when device work is queued ahead of the transfer; the test queues milliseconds of
  it, and without the wait the device received the second rows in place of the first on every run.
- **New harness: `scripts/performance-tests/resident-chain-microbench.sh`.** Four lanes per width -
  scalar CPU, op-at-a-time, resident chain, and the two operations on an activation already on the
  device - with the same dispersion rule, correctness check and device-memory reading as the
  round-trip microbench it builds on.
- No performance gate: no handler constructs the new classes, so the forward pass, MatVec, KV and
  batching paths are unchanged. The existing per-call GPU norm path is also unchanged, because it is
  the baseline the resident path is measured against.

**Session 93** — A turn ends where the template says it ends, whether the model says so in text or in a token that decodes to nothing

- **A reply no longer continues into an invented conversation.** Asked "Hello", TinyLlama answered
  "Hey! How are you doing today?", then wrote a `<|user|>` header, invented the user's reply, wrote
  an assistant header and answered that too — all of it streamed to the console as though the
  assistant had said it. Generation only ended a hundred tokens later, when the model finally
  produced an end-of-sequence token. The turn had in fact ended at the first header: every chat
  template marks a speaker change with one, and one can never legitimately appear inside the
  assistant's own content. Those headers are now turn boundaries, so the answer stops at
  "Hey! How are you doing today?" and the fabrication is never streamed.
- **The damage compounded across turns, which is why this is not cosmetic.** The console appends
  each reply to the conversation history and sends it back as context, so a fabricated dialogue
  became the model's own record of what it had said, and every later turn was conditioned on words
  no one wrote. Truncating at the header keeps the history to what the model actually answered.
- **One marker vocabulary, one filter, every surface.** `ChatTurnMarkers` now holds both the
  turn-end markers already recognized (`</s>`, `<|end|>`, `<|eot_id|>`, `<end_of_turn>`,
  `<|im_end|>`, `<|endoftext|>`) and the turn-opening role headers (`<|user|>`, `<|assistant|>`,
  `<|system|>`, `<|im_start|>`, `<|start_header_id|>`, `<start_of_turn>`), and `EosOutputFilter`
  stops on either. Because that filter is wired into single-request generation, static batching and
  the continuous engine alike, the interactive console, the OpenAI-compatible route, the native
  route and vision all truncate identically. A header split across several decoded pieces is held
  back rather than streamed, as turn-end markers already were.
- **Mistral's `[INST]` is deliberately excluded.** Square brackets around a common word appear in
  ordinary prose and in code, and truncating an answer on them would cost more than it saves; that
  template closes the assistant turn with `</s>`, which is caught already.
- **A role header that decodes to nothing now ends the turn too.** Phi-3 stores `<|user|>`,
  `<|assistant|>` and `<|system|>` as control tokens, and a control token decodes to the empty
  string because it is prompt scaffolding rather than content. A model emitting one was therefore
  invisible: nothing reached the text filter and the reply ran to the token limit. Turn markers are
  now recognised by token id as well, from a single list the tokenizer and the filter share, so the
  two halves cannot drift apart again — which is how this survived, the text half knowing the
  turn-end markers while the id half knew only the configured end-of-sequence id.
- No performance gate: the forward pass, MatVec, GPU residency, batching and KV paths are untouched
  and the change is confined to decoded-text filtering and one membership check per sampled token.
  Doubling the marker set would have doubled a scan that ran over the whole answer on every token,
  so the filter now rescans only the window within one marker length of the last emitted character
  — the per-token cost no longer grows with the length of the answer. The marker ids are scanned
  out of the vocabulary once at tokenizer load, not per token.

**Session 92** — The cost of a GPU operation with no device-resident activation is now a measurement, not a remembered number

- **The claim that moving RMS norm to the GPU makes decode slower is reproducible on demand.** That
  finding is why `CudaRmsNorm` is built, parity-tested and then deliberately left unused, and it has
  been carried in prose ever since — roughly eleven times slower on one live comparison, somewhere
  between 1.56 and 2.18 times slower on another at prefill scale. Neither could be re-run. A new
  harness, `scripts/performance-tests/rmsnorm-roundtrip-microbench.sh`, times the scalar CPU norm
  against the GPU norm's per-call upload, kernel launch and download, and both claims hold: on a
  GTX 1080 at hidden size 2048 the GPU path is **10.6 times slower at decode width** (one row) and
  **1.60 times slower at prefill width** (512 rows).
- **The gap narrows with width but does not close, and the two widths fail for different reasons.**
  At one row a fixed per-call cost dominates and the GPU loses by an order of magnitude. At 512 rows
  that cost is spread across the batch and the loss falls to a factor of 1.6, while about four
  megabytes is staged in each direction. Both widths are therefore reported separately and neither
  is at parity, so a result at one says nothing about the other.
- **The harness refuses to report a number it cannot stand behind.** GPU output is checked against
  the scalar path on every run and timings are withheld if they diverge, so a changed kernel stops
  the run rather than quietly producing timings for a different computation. A row whose repetitions
  disagree by more than 15% of their median is marked unscorable rather than averaged into a
  conclusion — which caught a real bad reading immediately: at the harness's first warm-up default
  the decode GPU row's repetitions spanned 37.9% and were correctly refused, so the defaults were
  raised until the same row spanned 2.3%. Device memory is reported either side of the run, and
  collection pauses and allocation are captured through the shared recording configuration.
- **A device-memory figure now says when it is not ours.** The device reports free memory for the
  whole GPU, not per process, so a stray process alongside a run lands in the reading: during
  bring-up a leftover test JVM holding 7.2 GB made the harness report 4.1 GB unreturned, which is
  memory it never allocated. The report now carries device capacity next to free bytes and says
  plainly when retention is larger than anything the harness could be holding, so a contaminated
  reading announces itself rather than being published as a leak.
- No performance gate: the harness adds a standalone class that no handler references, so the
  forward pass, MatVec, GPU residency, batching, KV and quantization paths are unchanged and there is
  nothing for a regression gate to detect. This is not a measurement boundary.

**Session 91** — A model's declared pre-tokenizer split is read and applied, and a file declaring one Juno has not implemented is refused

- **Text is now cut the way the vocabulary was trained to cut it.** A GPT-2 BPE vocabulary is built
  over text that was first split into pre-tokens by a fixed pattern, and its merges are only ever
  learned inside one of them. Juno merged a whole run of text in one pass, which admits pairs the
  training never produced, and nothing threw when it happened — the model simply received a token
  sequence it had not been trained on. The `tokenizer.ggml.pre` key names the split each file was
  built with, and Juno now reads it, cuts the text accordingly, and merges each piece on its own. Two
  divergence classes disappear as a result: a run of whitespace before a word (`"a  b"` was becoming
  `"a"` + `"  "` + `"b"` rather than `"a"` + `" "` + `" b"`, because the last space of a run belongs
  to the word after it) and groups of digits, where a date or a version string was grouped by
  whatever the merge table happened to allow. Measured against a second engine's tokenization of the
  same 33-line corpus, Qwen2.5-3B went from five divergent lines to none, Qwen3-1.7B from five to
  none, and Llama-3.2-1B from eight to none.
- **A file declaring a split Juno has not implemented is refused by name.** The implemented set is
  `qwen2` and `llama-bpe`, each checked line by line against a second engine's output on real files.
  Three models on disk declare something else, and they are now rejected at load with an error naming
  the declared type and listing what is implemented, rather than tokenized under a split that was
  never verified for them. All three were already refused for their architecture, so no file that
  loaded before this session fails after it; in single-node mode the tokenizer is read before the
  handler, so those three now report the tokenizer refusal rather than the architecture one.
- **A file that declares nothing is untouched, and that was verified rather than assumed.** The key
  governs BPE vocabularies only — a SentencePiece vocabulary takes no pre-tokenizer split, its word
  boundaries coming from the `▁` prefix — so it is not consulted for one, and a declared `default`
  means exactly what an absent key means. The same corpus was encoded before and after the change on
  the five files that declare nothing (TinyLlama, Phi-3.5-mini and Mistral-7B on SentencePiece,
  Phi-2 and moondream2 on GPT-2 BPE): identical token IDs on every line. The load line now names the
  active split, and a BPE vocabulary running without one says so.
- No performance gate: nothing here touches the forward pass, MatVec, GPU residency, batching, KV or
  quantization. This is not a measurement boundary either — the benchmark prompt is single letters
  separated by single spaces, which contains none of the constructs the split moves, and a harness
  run confirms the same prompt-token count at the same calibrated word length.

**Session 90** — Juno is measured warm, repeated and at the prompt length it was asked for

- **A prefill comparison now actually compares prefills.** The previous session made a prefill ratio
  conditional on both engines having prefilled comparable work, and withheld it otherwise. That rule was
  right, but nothing could satisfy it: the raw-prompt mode counted words, while the chat template wraps
  every request in role and control tokens — about 19 of them on TinyLlama — so a 128-word prompt
  prefilled 146 tokens, 14% over the requested count, and a 32-word prompt prefilled 50, 56% over. Every
  prefill ratio in the sweep would have been withheld, which is the one column the comparison exists to
  move. Each measured cycle now sends one short calibration request, reads back the `prompt_tokens` the
  engine actually produced, and corrects the word count by the difference; on TinyLlama at a requested
  128 that lands on 128 exactly. Nothing assumes a particular template, and the withholding rule still
  has the final say.
- **A generation ratio now requires tokens to have been generated.** The reference tool generates the
  requested token count whatever the model would rather do; Juno stops at a stop token. On a real sweep
  at 64 requested tokens, one model generated 64, one 49, one 22, and Qwen2.5-3B generated none at all,
  emitting a stop token immediately on every repetition. The comparison reported that last case as a
  ratio of `0` — which reads as infinitely slower than the reference when it means never measured. A
  run that generated nothing now withholds the generation ratio and states the reason and the finish
  reason instead, and the index carries a generated-token actual/requested column beside the
  prompt-token one. Where a model generated some but not all of the requested tokens the ratio is still
  published, with the shortfall noted: that reading is an average over a shorter and slightly cheaper
  span of context, an effect smaller than this host's measurement floor, so stating it beats discarding
  three models' figures.
- **`min_tokens` closes that gap, on every surface.** A request can now state how many tokens it must
  produce before an end-of-sequence token may end it, which is what makes a generation comparison
  like-for-like instead of merely honest about not being one. The new `MinTokenFloor` suppresses the
  end-of-sequence token below the minimum rather than ignoring it once sampled, so the model falls
  through to its next-best continuation instead of leaking a marker into the output, and it yields in
  the one case where a grammar has left end-of-sequence as the only legal token — masking it there
  would leave a distribution that cannot be sampled from. It is wired into all three generation paths
  (single request, static batch, continuous running set), both REST surfaces (`min_tokens` on chat
  completions, `sampling.minTokens` on the native route), the published contracts, and the embedding
  facade. A minimum above the maximum is rejected rather than clamped, so a caller is never quietly
  given fewer tokens than it asked for. On the model that previously generated nothing at 64 requested
  tokens, generation is now 32 of 32 with a published ratio where there had been no reading at all.
- **The native inference surface answers 400 for sampling it cannot honour.** The sampling parameters
  validate their own ranges and throw, and nothing on that surface caught it, so an out-of-range
  temperature or token count came back as a server error telling the caller Juno had broken rather than
  that the request was wrong. The chat surface already mapped these to 400. Both native routes,
  blocking and streaming, now do too — this was a pre-existing gap across every validated field, not
  only the new one, and the test covers temperature as well as the new minimum.
- **Juno readings are warm, repeated, and taken at a fixed heap.** The reference tool runs its own warmup
  and repetitions, while Juno was measured from a single request against a just-started JVM — so the
  compilation of the entire forward pass sat inside the measurement window, and every Juno figure on
  record before this is a cold one. `compare-llama-cpp.sh` gains `--juno-warmup` (default 2) discarded
  requests and `--juno-reps` (default 3) measured cycles, publishing the median with the min/max spread
  beside it, because a difference smaller than that spread is not a result on this host. A cycle is a
  whole engine start rather than another request in the same process, since model load, page-cache state
  and device residency all sit inside one. The JVM heap is now a fixed value per model rather than derived
  from the file size, so the collector does the same work in a run as in the baseline it is compared
  against; an off-table model keeps the derivation and its result is labelled `derived`. Each run also
  records the CPU governor, the turbo state and the GPU clocks with any active throttle reason, because a
  thermally throttled run and a real regression are otherwise indistinguishable.
- **The measurement window is now scoped to the request being measured.** Warmup forced this: warmup
  requests have to run in the same process as the measured one, since what they buy is compiled code, but
  a recording started with `--jfr` covers the whole process lifetime and would have held the discarded
  requests too. That is not a rounding error — the token-throughput figure is computed across the span
  from the first recorded token to the last, so it would have divided the measured token count by a span
  containing the warmups and the idle gaps between them. The comparison harness now starts the recording
  itself once the warmup requests have returned and stops it before the engine exits, under the same
  settings file every other recording site names, so overhead is unchanged. Verified on a real process:
  with two warmups and an 8-token measured request the recording holds 8 token events, not 24. `--jfr
  DURATION` becomes an upper bound on that window rather than the window itself, and a recording that
  reaches the bound still dumps.
- **Metrics can be extracted from a recording you took yourself.** The existing entry points serve the
  running engine — scan the working directory and map against `models.json`, or extract programmatically
  at shutdown — and both write to a fixed relative path, so a caller could only steer the output by
  changing its working directory. The new `JfrMetricsCli` takes one named recording to one named output
  file, needs no `models.json` entry, and fails on a missing or empty recording instead of writing a
  report of zeroes, which would otherwise read as a run with no collection pauses and no tokens. Covered
  by `JfrMetricsCliTest` (6 cases); the harness arithmetic is covered by a `--selftest` mode on the
  comparison script itself (24 checks, no model required).
- **Prefill and generation are now measured in two separate runs, and that was worth about half the
  generation figure.** The reference tool benchmarks the two separately and measures generation from an
  empty context; Juno measured both in one request, so its generation ran at the prompt length while the
  reference ran near zero, and decode slows as context grows. Harmless while Juno prefilled a short
  sentence, this became the dominant error once prompt-token parity raised the prompt to the requested
  length: on Phi-3.5-mini generation read 12.38 t/s measured after a 128-token prefill against 24.42 t/s
  measured in its own run. The comparison now runs a prefill run and a generation run per model and takes
  each figure from the run that measured it. Juno cannot reach a truly empty context, since the chat
  template wraps every request, so the generation run prefills about ten tokens against the reference's
  zero; that residual is recorded in every result rather than hidden.
- **A measurement now declares itself unscorable when its own repetitions disagree.** Each published
  index carries a `Scorable` column: a generation reading whose cycles span more than 15% of their median
  is not stable at the resolution a gate reads it at, and says so with the reason. This replaces a rule
  based on the longest collection pause, which was built first and then withdrawn on measurement — on
  this host the pause counter does not report time the application was stopped. One model produced 64
  tokens across token spans of 1110, 1120 and 1107 ms while its three pause readings were 633 ms, 5 ms
  and 4 ms; a 633 ms stop-the-world inside a 1110 ms span would imply more than twice the generation rate
  the model can reach. The pause rule rejected three readings that agreed to within 1% and passed one
  that spanned 31%, which the dispersion rule gets the right way round. Collection pauses are still
  reported, now including the share that overlapped the measured token span, as context rather than as a
  gate; a pause that does cost time appears as one slow repetition anyway. The same applies to lock and
  park totals, where the figure sums every thread and an idle pool exceeds wall time on a healthy run.
- **A test that failed one run in three no longer does.** A metrics assertion required the prefill and
  decode duration totals to equal the overall total by exact floating-point comparison. Both sides add up
  the same measured durations in different groupings, and that addition is not associative, so they could
  differ in the last bit. It now permits a difference of one part in a billion, which is still far tighter
  than any real miscount, and passed twelve consecutive runs. It had been halting the documented
  all-module test command before its last two modules.
- **The performance harness no longer leaves a process behind for every engine it starts.** Keeping the
  console session alive needs its input never to reach end of file, and that was arranged with a
  background loop that nothing ever cleaned up — one per launch, each respawning hourly, so they
  accumulated until a check for "is a benchmark still running" answered yes to processes from days
  earlier. The comparison harness now holds a named pipe it owns and releases it with the engine; a
  three-repetition run that previously left six leftovers now leaves none. Eight sibling smoke and
  comparison scripts still carry the same pattern and are unchanged for now, since several cannot be
  exercised without a GPU and real models.
- Unit tests: 1646 across eleven modules, 0 failures, 0 errors (46 skipped, all GPU-, ROCm- or
  missing-model-gated as before), in under 25 minutes.
- No performance gate: nothing here touches the forward pass, MatVec, GPU residency, batching, KV or
  quantization, and the only source change is an extraction entry point no inference path calls. This
  session is a measurement boundary, though, and a larger one than the last: a reading taken after it is
  warm, is a median of three cycles, sits at a fixed heap and prefills the requested token count, and a
  reading taken before it is none of those. Prefill ratios published earlier read as better than a
  like-for-like measurement supports, and generation ratios read as worse, because they were cold.

**Session 89** — `--gpu-layers auto` keeps device memory free for the forward pass, and every device allocation falls back to CPU instead of ending the process

- **A model larger than the card no longer dies at the first prompt.** `--gpu-layers auto` uploaded weight
  layers until the allocator refused, caught that, and kept what fit — so it finished with the card full and
  called it success. But weight upload is not the only consumer: a prompt wider than eight tokens takes the
  batched path, which dequantizes a whole packed weight matrix into a device scratch buffer (227 MiB for a 30B
  Llama), and the GPU-resident attention path allocates a key/value mirror. Both happen after the upload, so a
  model that loaded and decoded single tokens perfectly well aborted on the first real prompt with
  `cudaMalloc failed: rc=2`. `auto` now stops while that memory is still free, sized by the new
  `DeviceScratchBudget` from the widest matmul in the model plus the KV mirror, and learns the per-layer cost
  by measuring free device memory across the first upload. Covered by `DeviceScratchBudgetTest` (14 cases,
  no GPU required).
- **Every device allocation on the inference path now degrades instead of propagating.** The batched matmul
  falls back to the weight-stationary CPU path; the attention KV mirror and the attention kernel fall back to
  CPU attention, which is safe because the CPU key/value tensors are always written and the device copy is
  only ever a mirror. The attention fallback is taken at the dispatch boundary rather than at each allocation
  inside the kernel, so scratch the kernel allocates internally is covered by the same guard. Each path warns
  once rather than per matmul. Verified on an 18.2 GiB model on an 8 GiB card: four prompts in one session,
  coherent output, no failure, where the same command previously aborted on the first.
- **A mirror that has been given up stays given up.** The first cut of the fallback above dropped the device
  key/value mirror by unmapping it from the per-request table, then cleared the flag that had suppressed it.
  The next token found no mapping, so `computeIfAbsent` allocated a replacement — and device memory is never
  zeroed, so every position before the current one held whatever the allocator last left there. Attention was
  handed `seqLen = pos + 1` over that buffer and read it as conversation history. Nothing failed: token
  counts, timings and exit status all looked healthy while the logits were noise, and output became token
  soup from the moment the first fallback fired. A 30B Q4_K_M model on a card that could not hold it answered
  one short prompt and then produced nothing but garbage, while `JUNO_GPU_ATTENTION=off` stayed coherent on
  the same build — so the four-prompt verification above only held because that session never tripped the
  fallback. `DeviceKvCache` now tracks `validTokens`, the contiguous run of positions actually written, and
  `readableThrough(seqLen)` / `live()` gate every attention dispatch and every append. A mirror that runs out
  of memory is retired by closing it in place, never by unmapping it, so no empty replacement can appear
  behind it. Retirement is per mirror rather than per handler, so one layer or one request giving up no
  longer punches holes in the mirrors of the others — the previous flag was handler-wide and was reset after
  a single pass. The same watermark covers a request whose prefix was restored into the host tensors by
  `NodeKVCacheAdapter`, which never had matching device rows to begin with. Covered by
  `DeviceKvMirrorWatermarkTest` (5 cases, GPU-tagged).
- Performance gate: `compare-lora.sh --gpu --baseline 1f90b68 --current HEAD --reps 3`, published under
  `perf-compare/20260924T201548Z-lora`. Train **1.00x**, playback **1.00x**, status ok. The three ratios read
  as exactly 1 because train time is recorded at 1 s granularity (45000 ms on all six repetitions) and the
  median playback window landed on the same millisecond on both sides; the underlying repetitions do differ
  (576/597/575 ms baseline against 576/591/567 ms current), so this is a granularity artifact rather than one
  run reported twice. Recorded GPU dispatch counts are unchanged — 21913 against 21912 resident, 83190
  resident-transpose on both sides, and **0 CPU MatVec dispatches on both**, which is the result that matters
  here: the added guards displace nothing onto the CPU path. Note this gate cannot cover the mirror itself.
  `juno lora` ignores `--gpu-attention` (the run log carries that notice), so no device KV mirror is ever
  built on the LoRA path and every guard short-circuits before touching one; what the run establishes is the
  absence of collateral damage to the forward pass and MatVec. Mirror coverage is
  `DeviceKvMirrorWatermarkTest` plus a real multi-turn run on a model larger than the card.
- **Device scratch buffers stay consistent when an allocation fails.** `Q4KDequantScratch` and the FP16
  staging buffers freed the old buffer before allocating the new one and recorded the new size afterwards, so
  a failed allocation left the field pointing at freed memory and the size stale. That was unreachable while
  an exhausted device ended the process; making the failure survivable exposed it as an unrelated
  `cudaMemcpyAsync ... rc=1` on the next call. They now clear the field and size first, so a failure leaves an
  empty buffer that the next call re-allocates.
- Performance gate: `compare-lora.sh --baseline HEAD~1 --reps 3 --gpu`, published under
  `perf-compare/20260924T185248Z-lora`. Playback **0.99x**, train **1.02x**, both inside the measurement
  noise floor. The stronger result is that the recorded GPU operation counts are identical on both sides
  (21913 resident, 83190 resident-transpose, 0 CPU) with identical allocation, so the reserve displaces no
  layer on a model that fits the card. Three of six repetitions on both sides carried a ~635 ms collection
  pause; they fall in the training phase rather than the measured playback window, which is why that gate
  reads wall-clock time.

**Session 88** — One JFR configuration for every recording, GC and allocation in every metrics report, prompt-token parity for prefill comparisons

- **Every JFR recording is now taken under one settings file.** Juno starts recordings from six places, and
  they disagreed: the launcher `test` command used `profile` on both platforms, forked cluster-node JVMs used
  `default`, and the local, LoRA and cluster-coordinator recordings built their own from `default`
  programmatically. Two runs could therefore differ by their instrumentation overhead alone, which made every
  published throughput comparison weaker than it looked. `scripts/performance-tests/juno-perf.jfc` is now the
  single configuration, resolved by the new `JunoJfrSettings` for the in-process recordings and named directly
  by `scripts/run.sh`, `scripts/run.bat` and `ClusterHarness`. It is packaged into the `juno-player` jar, so a
  run started from a jar resolves the same settings a script-launched one does; override it with
  `JUNO_JFR_SETTINGS` or `-Djuno.jfr.settings`. A settings file that cannot be resolved falls back to the JDK
  stock settings and says so rather than changing the overhead quietly. The AWS deployment script keeps its own
  settings: it launches remote instances, not the benchmark host. Native-thread stack sampling deliberately
  stays at its stock interval — tightening it was behind a JFR sampler crash under `--gpu --mmq` on
  `--lora-play`.
- **The metrics report now covers the JVM, not only Juno.** `JfrMetricsExtractor` consumed `juno.*` events and
  nothing else, so no run could report a garbage-collection pause or an allocation rate — and a short
  measurement window holding one long pause reports a throughput drop that looks exactly like a code
  regression. The new `JdkEventBucket` adds `jdk.GCPhasePause` (count, maximum and total), allocated bytes,
  sampled allocation volume with a bounded per-site breakdown, execution samples with a bounded per-method
  breakdown, and monitor-contention and park time. Allocated bytes is the sum over threads of each thread's own
  running total, not of every sample, since the underlying field is cumulative per thread. Covered by
  `JfrMetricsExtractorJdkEventsTest`, which computes its expected values from the same recording so the
  assertions hold however many events the window caught.
- **A prefill comparison now requires both engines to have prefilled comparable work.**
  `compare-llama-cpp.sh` prefilled a fixed 57-character sentence unless `--raw-prompt` was passed, against a
  reference prefilling `n_prompt` tokens — roughly 20 tokens against 128 in the runs on record. That default is
  reversed (`--no-raw-prompt` restores the old behaviour for a Juno-only measurement), every result JSON records
  the real `prompt_tokens` beside `n_prompt`, and a prefill ratio whose deviation exceeds 10% is withheld with
  its reason stated in the JSON and in the published index rather than reported as a throughput gap. Generation
  ratios are unaffected. The index also gained garbage-collection and allocated-bytes-per-token columns and now
  states the unmatched thread count between the two engines explicitly.
- **The launchers size the JVM heap from the model file.** Juno reads GGUF tensors onto the Java heap, so
  the model has to fit in `-Xmx`, but every command defaulted to a fixed `4g` regardless of the model. A
  model larger than roughly 1.5 GiB of weights therefore died with an `OutOfMemoryError` naming whichever
  tensor happened to cross the limit, with nothing pointing at the heap — an 18 GiB model failed this way on
  a 62 GiB machine. `run.sh` and `run.bat` now derive it for `cluster`, `local`, `lora`, `test`, `merge` and
  `lora-import`: file size x1.5 plus 2 GiB, clamped to 4g..48g, which is the formula the performance
  comparison harness already used, so an interactive run and a benchmark run of the same model now get the
  same heap. An explicit `--heap` or `HEAP` still wins, and the derived value is printed when it is used.
  With no local file to measure — the `--hf` case before a download resolves — it stays at `4g`.
- No performance run: nothing here touches the forward pass, MatVec, GPU residency, batching, KV or
  quantization. The JFR configuration change does break strict comparability with previously published runs, so
  the first run taken under it becomes the new reference.

**Session 87** — Cluster loads fail closed, dead registry/Hazelcast surface removed, REST temperature 0 is greedy

- **A cluster node whose model cannot be loaded no longer serves stub output.** `EmbeddedNodeServer.loadShard`
  used to catch any load failure (unsupported architecture or quantization, missing tensor, missing file, bad
  adapter), install a fixed-logit stub and reply `success = true` with a message beginning `Stub shard`, while
  `ProcessPipelineClient` and `TensorParallelPipelineClient` only logged that message. The result was a
  healthy-looking cluster returning dummy logits. Now the node replies `success = false` with the reason and
  installs `UnloadedShardHandler`, which refuses forward passes (a node started with a real model also refuses
  them before its first successful load); both clients fail `loadShards()` on any node that reports failure; and
  `ClusterHarness.start()` stops the forked node JVMs before rethrowing, so a failed start leaves nothing running.
  Stub mode (no model path, used by tests) is unchanged. Covered by `EmbeddedNodeServerLoadFailureTest`, failure
  cases in `LoadShardsParallelTest` and `TensorParallelPipelineClientTest`, `UnsupportedArchitectureClusterIT`
  (forked JVMs, metadata-only GGUF) and, on real files, `ModelLiveRunnerIT` and the smoke script
  (`./juno cluster` in both modes, and no leftover `NodeMain` processes).
- **`RegistryService` and Hazelcast removed.** No source file used a Hazelcast API; the `RegistryService` RPCs
  (`GetShardMap`, `RegisterNode`, `RecomputeShards`) and their seven messages had no implementation and no
  caller. The proto section, the `hazelcast` dependency in `node`, `health`, `kvcache`, `registry` and
  `coordinator`, the root `hazelcast.version` property and managed dependency, and the unused port 5701 rule in
  `scripts/aws/juno-deploy.sh` are gone, and the comments that described a Hazelcast-backed registry now describe
  the in-memory code. Membership is fixed at cluster launch.
- **A REST `temperature` of 0 now selects greedy decoding.** `/v1/chat/completions`, `/v1/inference` and
  `/v1/vision/chat` only set the temperature, `TemperatureStep` skipped scaling below 1e-6, and `SampleStep` drew
  randomly unless the `greedy` flag was set, so `temperature: 0` sampled at temperature 1 (identical requests could
  return different text) while the CLI, which sets the flag, was deterministic. `SamplingParams.effectivelyGreedy()`
  (flag or temperature below 1e-6) is now the single rule used by the temperature, top-k, top-p and sample steps.
- No performance run: none of the changes touches the forward pass, MatVec, GPU residency, batching or KV code;
  the sampler change is one comparison per sampled token.

**Session 86** — Correctness and consistency audit: prefix-cache ownership on batched paths, fail-closed architecture dispatch, doc/code drift

- **Static micro-batching no longer resumes from KV it did not write.** `GenerationLoop.generateBatch()`
  consulted the prefix trie and registered a `<requestId>:prefix` entry per request, although each batched
  request's pipeline KV is keyed by its own request id and evicted when it finishes. A repeated (or extended)
  prompt in a later batch matched the stale entry, skipped prefill and decoded over zeroed KV; on real TinyLlama
  the greedy output degenerated (`[22443, 23600, 6845, 15945, 13, 13]` instead of `[1576, 7483, 310, 3444, 338,
  3681]`). Adding a session gate would not have been enough, because a session request inside a batch is also
  keyed by its request id, so the batch path now never reads or writes the trie and prefills every prompt in
  full. Reproduced first with a KV-ownership test double (`KvTrackingPipeline`, which records any forward pass
  that continues from a position not written under the same key) and on real weights
  (`TinyLlamaStaticBatchLiveTest`).
- **Same defect in `ContinuousBatchEngine`:** every non-hit slot registered a `<key>:prefix` trie entry, which
  dangles for stateless slots (their KV is evicted at retirement), so a later session request with the same
  prompt skipped prefill against KV it never wrote. Only session slots register trie entries now.
- **Unrecognized architectures no longer fall through to the dense Llama handler.** `ForwardPassHandlerLoader`
  now runs `LlamaTransformerHandler` only for `llama`, `mistral`, `tinyllama`, `qwen2` and `qwen2.5`
  (`LlamaFamilyArchitectures`), and rejects everything else without a dedicated handler with an `IOException`
  that names the architecture, before any tensor is read. Observed on the real files: `qwen35` failed on an
  unrelated missing tensor, `gemma4` failed with a heap error (or, given enough heap, on a missing tensor after
  loading 24 layers with sliding-window attention and logit softcapping ignored), and `mistral3` / `minimax-m2`
  failed on unsupported quantization types; a variant of any of them with the right tensor names would have run
  and produced fluent wrong output. `ForwardPassHandlerLoader.isSupportedArchitecture` exposes the same rule and
  `ModelLiveRunnerIT` asserts the rejection for such files instead of running the suite on them.
- Corrected documentation that described intent rather than wiring: `TensorShardContext`,
  `TensorParallelPipelineClient` and `ClusterHarness` (no node slices its weights; every node runs the full model
  and the coordinator sums N complete logit vectors), `FaultTolerantPipeline` (built and tested, not constructed
  by the production launch path), `CudaRmsNorm` (documented as automatic, actually never constructed), the
  sampler pipeline order (`Sampler` is now the only place it is stated; step javadocs are no longer numbered),
  the GBNF bounded-repetition cap (why it exists and that its value is not measured; the error now states the
  limit), the LoRA optimizer (AdamW with LoRA+ groups, not Adam), the CPU SIMD description, the documented
  `mvn test` module list (now includes `vision` and `metrics`) and the live-IT invocation (`-DMODELS=`), and the
  `docs/agent-arch.txt` sections for architecture dispatch, prefix-cache ownership, tensor parallelism and fault
  tolerance. Internal planning-stage numbers and planning-file pointers were removed from 33 `src/main` files,
  including two exception messages and two CUDA kernel headers.
- Tests: `StaticBatchPrefixCacheSessionGatingTest`, `ContinuousPrefixCacheGatingTest`,
  `TinyLlamaStaticBatchLiveTest`, `ForwardPassHandlerLoaderArchitectureTest`, plus
  `scripts/performance-tests/smoke-consistency.sh` (real-file architecture audit and a batching check over
  both REST surfaces on CPU and GPU). No performance run: the change removes a trie lookup and write from the
  batch path and one redundant write per continuous slot, and touches no MatVec, KV-layout, GPU-residency or
  quantization code.

**Session 85** — Prefill GPU-residency fixes: pinned staging memory + adaptive chunk sizing (Phase A) **feature complete**

- Pinned host-staging memory: new vendor-neutral `GpuBindings.hostMalloc`/`hostFree`
  (`cudaMallocHost`/`cudaFreeHost`; `hipHostMalloc`/`hipHostFree` on ROCm) replaces plain
  `Arena.ofConfined()` staging in `CudaMatVec`'s three batched-GEMM paths
  (`sgemmHalfBatched`, `sgemmHalfBatchedGemm`, `sgemmQ4KBatchedGemm`) and
  `CudaRmsNorm.normalizeBatch`, grown-and-kept-max the same way the existing
  device-side scratch already is.
- Adaptive whole-prompt prefill chunk sizing for `--schedule static` on GPU:
  `PrefillBatchOptions.resolveAdaptive` sizes the chunk to cover the whole
  prompt in one window when there is enough free VRAM, using a new live
  `GpuBindings.memGetInfo`/`GpuContext.freeVramBytes()` query
  (`cudaMemGetInfo`/`hipMemGetInfo`) — the plan's original assumption that
  `--gpu-layers auto`'s existing budget check could be reused turned out to
  be wrong on inspection (it is a reactive per-layer upload-and-catch-OOM
  loop, not a predictive query), so this needed its own minimal binding.
  Floored at the old fixed 32 (can only grow the chunk vs today, never
  shrink it) and capped at 65536 tokens; `--prefill-batch N` still works as
  an explicit override on every surface; `--schedule continuous` and
  CPU-only runs keep the fixed 32-token default unchanged.
- Wired into the local single-shard REPL only (`ConsoleMain.runLocalRepl()`),
  which covers base inference, `--lora-play`, `--parallel`, and vision since
  they share the same `GenerationLoop`; cluster REPL and the LoRA train REPL
  keep the old fixed-32 path, named follow-up.
- Live smoke test (real GTX 1080, `mistral-7b-instruct-v0.1-q4_k_m.gguf`,
  `--gpu-layers auto --mmq auto`, real 488-token chat prompt): adaptive
  default resolved to a 24889-token chunk (1 `PrefillBatch` call vs 16 under
  the old fixed 32), measuring **-30% prefill time, -27% request wall time**,
  3.06x fewer `MatVec` launches. Correctness relies on the pre-existing
  `LlamaTransformerHandlerPrefillChunkParityTest` (chunk-boundary numeric
  identity already proven generically across chunk sizes, not just 32).
- Phase B checkpoint (re-measure GPU-resident Rope/SwiGlu under pinned
  memory, go/no-go): **no-go** — still 1.56-2.18x slower than CPU scalar,
  confirming the bottleneck is per-launch overhead with no
  activation-residency chain, not memcpy speed. `RopeKernel`/`SwiGluKernel`
  not built.
- This session's `nsys` install could not reproduce the original
  `cudaMemcpyAsync`-collapse timeline verification (fails on every
  invocation, including a bare argument-free `nsys profile -- echo hi` — an
  environment defect); end-to-end wall-clock evidence and green
  parity/regression tests are relied on instead, honestly flagged as an open
  re-verification.
- §2 regression: `compare-llama-cpp.sh --gpu` (default 4-model set),
  failures=0; `compare-lora.sh --gpu --baseline release-0.1.2`, **ok** (train
  1.00x, playback tps 0.87x ≥ 0.80 gate).

**Session 84** — Draft-model speculative decoding (`--spec-type draft-simple`) **feature complete**

- `--spec-type none|ngram-simple|draft-simple` + `--model-draft PATH`
  (`JUNO_MODEL_DRAFT`; local REPL only). `draft-simple` drafts tokens from a
  second, independently-loaded GGUF model instead of an in-request ngram
  cache, reusing the same `GenerationLoop.generate()` draft/verify loop and
  batched `forwardVerify` path the ngram mode already established. Both
  strategies now implement a shared `DraftProposer` interface
  (`propose`/`observe`/`close`) so the loop itself does not care which one is
  active.
- New `DraftModelSession` (coordinator module): drives the draft model
  through its own persistent KV session with ordinary greedy `forward()`
  calls (one per drafted token, feeding its own prediction back in — the same
  shape a plain non-speculative decode step already takes), then reconciles
  that tentative continuation against ground truth after every round by
  walking forward from the last agreed position and issuing at most one
  corrective `forward()` call on the first disagreement — no bulk resend of
  the drafted window, and no explicit KV-truncate API, since KV storage is
  indexed by absolute position and a later real write simply overwrites a
  stale speculative one.
- `GenerationLoop`'s constructor fails closed when `--spec-type draft-simple`
  is given without a loaded draft pipeline, or when the draft and target
  models' vocabulary sizes differ — draft-proposed token ids are compared
  directly against the target's own sampled ids, so a vocab mismatch would
  otherwise silently compare incompatible id spaces.
- Wired for the local single-shard REPL only (`ConsoleMain.loadDraftPipeline()`
  loads the draft model sharing the target's `MatVec`/`GpuContext`, never
  carrying LoRA adapters or vision wrapping); `--lora-play`, LoRA train, and
  cluster/tensor-parallel launches fail closed at CLI-parse time with an
  explicit error rather than silently ignoring `--model-draft`.
- Live smoke test (TinyLlama Q4_K_M as `--model-draft`, Mistral-7B Q4_K_M as
  the target, both sharing the same 32000-token vocabulary, GTX 1080, greedy
  decode, same maximally-repetitive prompt as the ngram smoke test): output
  byte-identical to `--spec-type none` (token identity holds), draft
  acceptance **55.2%** — but wall-clock tg **regressed to 0.52×** (19.78 →
  10.35 t/s), not an improvement. `juno.MatVec.count` nearly quadrupled
  (7,965 → 31,058) because the draft model's own decode/prefill/resync calls
  route through the same global `MatVec` span the target uses — unlike the
  ngram cache's free lookups, a draft *model*'s proposals cost a real forward
  pass per token, and on this GPU that cost is not offset by the verify-side
  savings. Honestly reported as a negative result, not hidden — see
  `docs/performance.md` / `docs/perf-compare/README.md`.
- §2 regression: `compare-llama-cpp.sh --gpu --models mistral` (default
  `--spec-type none`), failures=0; `compare-lora.sh --gpu --baseline
  release-0.1.2`, flat as expected (LoRA never routes through `forwardVerify`
  or touches `--model-draft`).
- Vision, ROCm, and the remaining handler families' `forwardVerify` overrides
  remain the same named follow-ups the ngram mode already carried — not
  reintroduced or re-scoped here.

**Session 83** — Ngram speculative decoding (`--spec-type`) **feature complete**

- `--spec-type none|ngram-simple` (`--spec-ngram-n`, `--spec-ngram-m`; default
  `none`, byte-for-byte identical to the pre-speculation decode path).
  `NgramDraftCache` (coordinator module) indexes every `n`-gram seen so far
  (prompt + generated tokens) against the token that followed it — no second
  model, no static corpus — and `GenerationLoop.generate()` drafts up to `m`
  tokens per round, verifies the whole window against this model in one
  batched pass, and emits the target model's own prediction at the first
  mismatch.
- New node-module primitive: `ForwardPassHandler.forwardVerify` /
  `InferencePipeline.verifyDraft` / `VerifyBatchResult` — sibling to the
  existing `forwardBatch`/`BatchForwardResult` prefill path, but keeps every
  window position's logits instead of discarding all but the last.
  `LlamaTransformerHandler.forwardVerify` reuses the same
  `runLayersBatch`/`outputProjectionBatch` machinery `forwardBatch` already
  has (one GEMM per weight per layer over the whole window), so Llama /
  Mistral / Qwen2 get real batched-GEMM verification; Phi-2/Phi-3/Qwen3/
  Qwen3-MoE and cluster/tensor-parallel pipelines fall back to the
  correctness-preserving serial default (no speed benefit there yet, named
  follow-up).
- Sampling runs exactly once per verify position, in order, and always emits
  its result whether or not it matches the draft — this keeps rng/grammar
  state, and therefore the emitted token, byte-identical to plain decoding
  regardless of draft accuracy (verified both by unit tests and a live
  TinyLlama smoke test at temperature 0).
- Wired for `GenerationLoop.generate()` (single-request decoding) only;
  `generateBatch` (static multi-request batching) does not draft/verify yet —
  the local REPL/API launcher warns at startup when both `--spec-type` and a
  `--parallel > 1` batch config are configured together, rather than silently
  dropping speculation under concurrent load.
- **A real correctness bug was found and fixed via a live smoke test, not the
  unit suite**: the first cut fed drafted tokens directly as the verify
  window's input row-for-row, silently overwriting the KV entry for the
  already-confirmed token at the window's first position with an unverified
  draft token's embedding — garbled output against a real model, even though
  a scripted (non-causal) test double couldn't catch it. Fixed by shifting
  the verify window by one position (row 0 = the already-confirmed last
  token, rows 1..M-1 = the first M-1 drafted tokens). See
  `docs/perf-compare/README.md`'s writeup for the full story.
- Live smoke test (TinyLlama Q4_K_M, GTX 1080, maximally-repetitive prompt,
  greedy decode): **94.9%** draft acceptance, decode rounds down ~16× (903
  single-token forwards → 57 forward/verify calls), but wall-clock tg
  improved only **~7%** (59.1 → 63.3 t/s) — `Attention` JFR count/time
  roughly halved (the real saving, from batching multiple query positions
  into one attention dispatch per round) while `MatVec` time was flat to
  slightly higher (a batched-window GEMM over several rows costs more per
  call than a single-row GEMV). Honestly reported, not overclaimed — see
  `docs/performance.md` / `docs/perf-compare/README.md`.
- JFR: new `juno.Speculation` event (`draftTokens`/`acceptedTokens`),
  aggregated by `JfrMetricsExtractor` into `juno.Speculation.{count,
  draftTokens.sum, acceptedTokens.sum, acceptanceRate}`.
- §2 regression: `compare-llama-cpp.sh --gpu --models tinyllama` (default
  `--spec-type none`), failures=0; `compare-lora.sh --gpu --baseline
  release-0.1.2`, flat as expected (LoRA never routes through
  `forwardVerify`).
- Vision, ROCm, and the remaining handler families' `forwardVerify` overrides
  are named follow-ups, not claimed as working.

**Session 82** — Embeddings API (`POST /v1/embeddings`) **feature complete**

- OpenAI wire-compatible `POST /v1/embeddings`, opt-in via `--embeddings` (off
  by default — a server started without it returns HTTP 400
  `embeddings_disabled` rather than 404 or a silent no-op). `--pooling
  mean|cls|last` (default `mean`) reduces the RMS/LayerNorm-normalized hidden
  state at every prompt position to one vector via the new
  `EmbeddingPooling`/`PoolingMode` (node module). Batch string `input`,
  deterministic output, OpenAI-shaped `usage`/`data` response.
- `InferencePipeline.embedTokens` is a new default method that throws
  `UnsupportedOperationException` — a fail-closed contract only
  `LocalInferencePipeline` overrides. Distributed pipelines (gRPC node
  clients, tensor-/pipeline-parallel `cluster` launchers) inherit the
  default and return HTTP 400 `embeddings_unsupported` on every request
  instead of a 500 or a silently wrong vector, matching `--schedule
  continuous`'s existing local/single-shard-only scope.
  `LocalInferencePipeline.embedTokens` generalizes the pre-existing
  `embedLastToken` loop to keep every position's hidden vector instead of
  discarding all but the last (no extra compute — that work was already
  happening); both now call `evict(requestId)` before returning, fixing a
  pre-existing per-request KV-cache leak that had gone unnoticed because
  `embedLastToken`'s only prior caller (`JunoPlayer.embed`) is rarely used at
  volume.
- `EmbeddingsHandler` (coordinator module) runs directly on the Javalin
  request's own thread, bypassing `RequestScheduler`/`GenerationLoop`'s
  sampler-driven decode loop and its queue-depth/429 semantics entirely — a
  deliberate v1 scope choice, documented rather than silently assumed.
- Live-smoked against a real TinyLlama GGUF (not just unit-test doubles):
  correct hiddenDim-length vectors, batch input, determinism, invalid-input
  400s, chat completions unaffected, and a `--lora-play` combination (the
  embedding path runs through the LoRA-wrapped handler chain, so embeddings
  reflect the loaded adapter rather than bypassing it). LoRA train mode and
  `cluster` mode both print a startup warning when `--embeddings` is passed
  but cannot honor it, rather than ignoring the flag silently.
- §2 regression: `compare-llama-cpp.sh --models tinyllama --cpu --vector 0
  --no-jfr`, failures=0 — a regression spot-check per the API-only
  carve-out (no MatVec/forward/KV/vision path touched); not a published
  multi-model bake-off.
- Vision + `--embeddings` combination is an unverified follow-up (documented,
  not claimed as working).

**Session 81** — GGUF chat template + Hugging Face Hub download **feature complete**

- Prefer a GGUF's own embedded `tokenizer.chat_template` metadata, rendered
  through a restricted Jinja subset (`MiniJinjaTemplate`), over the named
  template registry; falls back automatically when the metadata is absent,
  unparseable, or fails a smoke render. `GgufChatTemplateResolverTest` — 9
  tests, including real-GGUF spot checks (Phi-3.5, TinyLlama).
- Manual multi-turn testing against the real TinyLlama GGUF surfaced a
  whitespace bug the automated substring/ordering checks missed: block tags
  (`{% %}`) without explicit `{%-`/`-%}` dashes left stray blank lines that
  compounded every turn, degrading generation by turn 3-4. Fixed by
  implementing Jinja2's own `trim_blocks`/`lstrip_blocks` **defaults** (the
  behavior HF's `apply_chat_template` and other common renderers assume) —
  most real-world templates rely on this default rather than writing dashes
  themselves. New exact-match regression test
  (`default_trim_blocks_and_lstrip_blocks_apply_without_explicit_dashes`)
  locks in the fix.
- `--hf repo[:quant]` resolves and downloads a GGUF from the Hugging Face
  Hub into the effective model path (`Q4_K_M` preferred quant, resume +
  ETag cache under `~/.cache/juno/models`, no Python dependency); fails
  closed when `--hf` and `--model-path` disagree. `HfGgufFetcherTest` — 16
  tests against a local mock HTTP server.
- A live run against the real Hub (`TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`,
  668 MB) surfaced two bugs the mock-only tests missed: the fetcher's
  `HttpClient` didn't follow redirects, so every real download failed
  against the Hub's CDN-redirecting `/resolve/main/...` endpoint; and a
  nonexistent or private repo surfaced as a bare "HTTP 401" instead of a
  clear "not found" message (the Hub API conflates the two cases
  deliberately, to avoid disclosing private-repo existence). Both fixed,
  with regression tests (redirect-following, 401-message) added.
- LoRA train / `--lora-play` keep the named template only (explicit no-op,
  startup notice) so train-time and inference-time formatting stay
  identical for adapter recall; vision + embedded template is an unverified
  follow-up.
- §2 CPU regression spot-check `target/perf-compare/20260914T181535Z/`
  (`--cpu --vector 0 --models tinyllama`, failures=0) — not a published
  multi-model bake-off; this change touches no MatVec/forward/KV path.

---

## Status 

**Session 80** — Function calling / tools **feature complete**

- OpenAI `tools` / `tool_choice` on chat completions: prompt inject for
  Llama 3 / ChatML / Qwen3; parse `<tool_call>` into `message.tool_calls`.
  `tool_choice=none` never emits tools. `required` / named choice uses GBNF.
  Unsupported templates and grammar conflicts fail closed.
- Bake-off [`docs/perf-compare/20260913T032734Z/`](docs/perf-compare/20260913T032734Z/)
  (`--cpu --vector 0`, failures=0). Cross-feature smoke
  `target/tools-smoke/20260913T025903Z/` (required `tool_calls`, template
  fail-closed, `--parallel 2`).

---

## Status 

**Session 79** — Constrained decoding (GBNF + JSON Schema) **feature complete**

- Sampler GBNF engine + JSON Schema subset compiler; grammar masks logits
  before temperature / top-k / top-p. `GrammarEvalTest`: 20 schemas, ≥95%
  parseable JSON under an adversarial logit prior.
- OpenAI `response_format` `json_object` / `json_schema`; `x_juno_grammar`;
  CLI `--grammar-file` / `--json-schema-file` (local + cluster). LoRA train
  is an explicit no-op. Unsupported schema keywords fail closed.
- Bake-off [`docs/perf-compare/20260912T193402Z/`](docs/perf-compare/20260912T193402Z/)
  (`--cpu --vector 0`, failures=0). Cross-feature smoke
  `target/grammar-smoke/20260912T193149Z/` (JFR `juno.GrammarConstrained`).

---

## Status 

**Session 78** — Packed-Q4 GPU GEMV (Q8_1 + integer-dot) speed follow-on

- Device path quantizes the activation to Q8_1 once, then integer-dots packed
  Q4_K / Q5_K / Q6_K weights (`quantize_q8_1` + fused GEMV). Default `--mmq` stays **off**.
- Bake-off [`docs/perf-compare/20260911T235203Z/`](docs/perf-compare/20260911T235203Z/):
  Phi-3.5 **19.3** tg (**0.33×** peer — program 0.5× still unmet);
  Mistral-7B on 8 GiB `--gpu-layers auto` **15.3** tg (**0.43×** peer — 0.15× **met**).
  JFR `cuda_resident_q4k` on all four models (cpu.count=0).
- Paired [`20260911T235353Z`](docs/perf-compare/20260911T235353Z/): Phi-3.5 `--mmq on`
  is **1.51×** `--mmq off` (12.8 tg). Kernel p95 ≈ **0.32 ms** (was ≈ 2.3 ms).
- LoRA [`20260911T235455Z-lora`](docs/perf-compare/20260911T235455Z-lora/) **ok**
  (train 1.00×, playback 0.88× vs release-0.1.2).
- Docs may state a measured decode win vs `--mmq off` on CUDA — not peer latency.

---

## Status 

**Session 77** — OpenAI field parity (`stop` / `seed` / `presence_penalty`) **feature complete**

- `SamplingParams` gains `presencePenalty`, `stopStrings`, `seed`; `PresencePenaltyStep`
  in the sampler pipeline; seeded `Random` on decode loops.
- `StopSequenceFilter` holds back / truncates OpenAI stop sequences; single-token
  stop strings merge into stop token ids via the tokenizer.
- `response_format` fail-closed (HTTP 400) unless absent or `type=text`.
- Docs / OpenAPI updated; `logit_bias` and `user` remain ignored with honesty.
- §2 CPU regression [`docs/perf-compare/20260911T221215Z/`](docs/perf-compare/20260911T221215Z/)
  failures=0 (GPU driver unavailable this run). Smoke
  run 20260911T223000Z:
  seed match, stop truncates, `presence_penalty` 200, `response_format` 400.
- Next: constrained decoding / grammar.

---

## Status 

**Session 76** — Mixed chunked prefill under continuous schedule **feature complete**

- Bake-off [`docs/perf-compare/20260911T204721Z-mixed-prefill/`](docs/perf-compare/20260911T204721Z-mixed-prefill/):
  short mean TTFT **0.327×** admit-time baseline (4552 vs 13929 ms); JFR
  `ContinuousStep.prefill_chunks=12` proof **PASS**. Short TPOT rises under mix
  (shared steps) — documented tradeoff. Short-decode TTFT bound ≤ **5702 ms**
  (1.25× measured max) on this recipe.
- Admit no longer blocks on full prompt eval; `ContinuousPrefillState` +
  `ContinuousMixedStepPolicy` (decode preferred when step slots full).
- §2 [`20260911T204900Z`](docs/perf-compare/20260911T204900Z/) failures=0;
  LoRA [`20260911T205447Z-lora`](docs/perf-compare/20260911T205447Z-lora/) **ok**
  (train 1.00×, playback 0.86×). Smoke run 20260911T205500Z.

---

## Status 

**Session 75** — Continuous batching scheduler (`--schedule continuous`) **feature complete**

- Bake-off [`docs/perf-compare/20260911T194430Z-continuous/`](docs/perf-compare/20260911T194430Z-continuous/):
  multi-session TPS continuous **0.86×** static (synchronized 8-way); concurrent SSE
  `juno.ContinuousStep` shared-step proof **PASS** (max_decode_batch=8); prefix session
  hit rate **0.875**. P1 “SSE beats static” gate **unmet** on this synchronized recipe.
- §2 regression [`20260911T195008Z`](docs/perf-compare/20260911T195008Z/) + LoRA
  [`20260911T195711Z-lora`](docs/perf-compare/20260911T195711Z-lora/) **ok** (train 0.98×,
  wall play 0.88×). Health exposes prefix counters; JFR extracts ContinuousStep.
- `compare-schedule.sh`; §6 smoke run 20260911T200500Z.
  Next: mixed chunked prefill.

---

## Status 

**Session 74** — Continuous batching scheduler (`--schedule continuous`) **in progress**

- Local / in-process running-set engine: overlapping decode shares `forwardBatch`;
  SSE and publisher streams join the running set (static schedule still isolates SSE).
- Cluster / TP / PP **auto-fallback to static** (`WARN: continuous unsupported on cluster; using static`)
  before handlers load so KV path stays dense.
- Prefix cache: lookup/hit counters; session skip; trie kept after stateless complete.
- Per-request `x_juno_loras` fail-closed under continuous. Bake-off / JFR TTFT still open.

---

## Status 

**Session 73** — Block KV allocator (`--kv-page-size` / dual path) **feature complete**

- Start P1 step 2: `KvBlockPool` + `KvPageTable` with unit tests (allocate/free, gather, concurrent).
- Manager plumbing: `PagedKvTensor` / `PagedKvArena` / `PagedKvCodec`; `KVCacheManager`
  optional arena; `NodeKVCacheAdapter` flush/restore for paged + q8_0 payloads.
- Dual-path handlers: `SessionKvTensor` / `SessionKvLayout`; dense under `static`,
  paged gather under `continuous`; LoRA train stays ephemeral float (warn); Llama
  schedule parity test.
- Gather-tax microbench **PASS** (4.61% at batch 8 / ctx 8k after F16 page-bulk gather);
  `MAX_SEQ_LEN` → 32768; report [`20260910T214300Z-gather-tax.md`](docs/perf-compare/20260910T214300Z-gather-tax.md).
- CLI: `--schedule` / `--kv-page-size` in ConsoleMain + `run.sh` / `run.bat`; cluster `-D` forward;
  howto/README; smoke run 20260910T220100Z.
- §2 bake-off [`20260910T222026Z`](docs/perf-compare/20260910T222026Z/) failures=0;
  LoRA [`20260910T221031Z-lora`](docs/perf-compare/20260910T221031Z-lora/) **ok** (wall play 0.88×).
  Next: continuous scheduler.

---

## Status 

**Session 72** — Quantized KV cache (`--cache-type-k/v`) **feature complete**

- Add `Q8_0KvCodec`, `CacheTypeOptions`, `DenseKvTensor`; CLI `--cache-type-k|v f16|q8_0`
  (default `f16` = current float32 path). Wire inference KV in all text + LoRA play handlers.
- Adapter flushes typed payloads; unit + Llama logit parity tests green.
- Cluster: launchers forward flags; `ClusterHarness` passes `JUNO_CACHE_TYPE_*` to forked nodes.
- Bake-off [`20260910T170557Z`](docs/perf-compare/20260910T170557Z/); LoRA [`20260910T180703Z-lora`](docs/perf-compare/20260910T180703Z-lora/) **ok**
  (wall playback 0.88×). `compare-lora.sh` gates on wall tps; JFR `tps_jfr` informational.

---

## Status 

**Session 71** — `--mmq` VRAM-fit ship + shared-activation Phase 1

- Amend Phase B exit: `--mmq` ships as **VRAM-fit** (default off); ≥1.3× tg vs FP16-resident
  deferred to a tile Q4 kernel follow-on (bake-off showed MMQ slower when both fit).
- Add `MatVec.sgemvSameX` (CUDA/ROCm): one activation H2D + coalesced sync for Q/K/V and
  gate/up; wire into `LlamaTransformerHandler` decode; parity `SgemvSameXParityTest`.
- Docs: `performance.md`, `howto.md`.

---

## Status 

**Session 70** — LoRA playback fused Q4_K MMQ (Phase 1 complete)

- Wire `--mmq` into `--lora-play` via `LoraMmqPolicy` + `ResidentQ4KWeight`
  (playback-only; train stays FP16/FP32 and warns once when `--mmq` is preferred).
- `ConsoleMain` sets `juno.lora.play.path` for in-process local play (cluster already did)
  and prints a REPL line when playback MMQ is active (JUL is off without `--verbose`).
- Play OOM uses `LoraResidentUpload.runPlayback` (close Q4 → CPU; no train FP16 microbatch retry).
- Unit: `LoraMmqPolicyTest`, `LoraResidentUploadTest` playback OOM, `LoraResidentWeightsTest` Q4 close/CPU matVec.
- GPU: `LoraQ4KPlaybackParityTest` (packed GEMV then LoRA delta vs CPU, `1e-2`; close / double-close).
- Smoke (GTX 1080): play JFR `cuda_resident_q4k.count=4020` + recall; train ignore-mmq + finite loss;
  `compare-lora.sh --gpu --baseline release-0.1.2` ok (train 0.96×, play tps 0.89×) → `20260905T031520Z-lora`.

---

## Status 

**Session 69** — Fused Q4_K GPU matmul prototype (`--mmq`)

- Add `--mmq on|off|auto` / `JUNO_MMQ` (default off): keep Q4_K weights packed
  on device and run a PTX fused dequant+GEMV instead of FP16-resident cuBLAS.
- New: `MmqOptions`, `CudaDriverBindings`, `Q4KMmqKernel`, `DeviceQ4KMatrix`,
  classpath `q4k_gemv.ptx` (sm_60+), JFR backend `cuda-resident-q4k`.
- Wire into `LlamaTransformerHandler` for Q4_K projections (non-Q4_K stays FP16).
- Parity: `Q4KMmqParityTest` (GPU). Bake-off vs FP16 path still open.

---

## Status 

**Session 68** — Vector API SIMD for CPU quantized matmul kernels, plus tunable row-parallel pool

- Vectorize dot-product accumulation in sgemmQ4KWeightStationary,
  sgemmQ5KWeightStationary, sgemmQ8_0WeightStationary via new
  VectorQuantKernels (jdk.incubator.vector), with scalar fallback if the
  module is unavailable.
- Vectorize Q8_0 dequantization, gated by a runtime self-test against the
  full signed-byte range.
- Add SimdThreadPool: dedicated ForkJoinPool for the same kernels' row-parallel
  loop, size tunable via -Djuno.simd.pool.size (default unchanged).
- Add JUNO_JVM_OPTS passthrough in scripts/run.sh, scripts/run.bat, and
  ClusterHarness's forked node JVMs, for ad hoc JVM flag overrides.
- Add --add-modules jdk.incubator.vector to compiler/surefire/run scripts/
  AWS deploy script/ClusterHarness.
- Add startup diagnostics (SIMD width, pool parallelism) in ConsoleMain.
- Unit tests: VectorQuantKernelsTest, SimdThreadPoolTest.
- Measured ~30% prefill reduction on moondream2-q5_k CPU inference; gap to
  the reference engine remains, mainly Q4_K/Q5_K dequant still scalar and activations
  still float32 (the reference engine int8-quantizes activations).

---

## Status

**Session 67** — locked down the Session 66 SIMD benchmark against the raw
JFR logs, phase by phase, to separate what actually moved from what's just
run-to-run noise.

Cross-checked every phase sum against both runs' JFR output directly (not
estimates): `qkvProj` 66,313.7ms → 57,426.5ms (-13.4%), `woProj+ffn+residuals`
106,183.5ms → 62,412.8ms (-41.2%), total prefill 178,222.6ms → 124,690.3ms
(-30.0%). `rope+cacheWrite` and `attention` also moved (-8.3%/-17.9%) despite
neither being touched by `VectorQuantKernels` — recorded as the scheduling
noise floor on this box, not a SIMD effect.

Confirmed decode is genuinely unaffected: `matVec` p95 4.488ms vs 4.467ms,
within noise, as expected since decode uses the single-token path, not
`sgemm*WeightStationary`. Flagged that the two runs' raw tok/s and token
counts (22 vs 47 tokens, temperature=0.3) are not a valid before/after
comparison — only the fixed 741-token prefill window is apples-to-apples.

**Conclusion for the record:** a real, measured 30% prefill reduction,
isolated to the two call sites that route through `VectorQuantKernels.dot`;
output stayed coherent both runs; still ~3.4x off the reference engine's ~30-36s
reference on the same hardware, because only the dot-product accumulate loop
is vectorized so far, not the Q5_K/Q4_K/Q8_0 dequantization bit-unpacking.
That remains the next lever, same as flagged in Session 64/63.

---

## Status

**Session 66** — first real hardware run of the Session 65 SIMD accumulate
kernel against the fixed 741-token vision-chat benchmark from Session 64's
handoff doc.

Total prefill 178.2s → 124.7s (-30%). Confirmed from the log that
`VectorQuantKernels.AVAILABLE` was true (no "jdk.incubator.vector
unavailable" fallback message), so the SIMD path actually ran, not the
scalar fallback. `finish_reason: stop`, coherent output, no numerical
garbage.

Per-phase: `qkvProj` -13.7%, `woProj+ffn+residuals` -41.2%, attention/rope
roughly flat (both untouched code paths — not evidence of anything). The
much bigger win on `woProj+ffn+residuals` is tentatively attributed to
`wUp`/`wDown` being ~4x larger than the QKV projections, giving more
parallel accumulate work per call to amortize thread-dispatch/dequant
overhead against — a plausible read from the shapes, not confirmed by
profiling this run.

Takeaway: this is the win from the lower-risk half of the SIMD work only
(dot-product accumulate). The Q5_K bit-unpacking dequant phase is still
scalar and is now the limiting factor, consistent with landing at ~30%
instead of the 20-40x per-core gap the original FLOP analysis predicted for
a full rewrite. The old unexplained per-layer timing variance (Session 64)
is still present, unchanged by this session — confirmed independent of the
SIMD work, not fixed or worsened.

---

## Status

**Session 65** — implemented the Vector API SIMD kernel spec'd out at the end
of Session 64, plus all the build/run plumbing it needs.

Resolved the open module question first rather than assuming: confirmed JDK
25 (JEP 508) and JDK 26 (JEP 529, current as of Aug 2026) both still ship the
Vector API as `jdk.incubator.vector`, not finalized — so `--add-modules
jdk.incubator.vector` is required at both compile and run time.

**New:** `VectorQuantKernels` (`node` module) — vectorizes only the
dot-product accumulation phase of the Q4_K/Q5_K/Q8_0 weight-stationary
kernels, deliberately leaving the bit-unpacking dequant phase scalar as a
documented follow-up rather than risk an unverified SIMD byte/float shape
conversion in correctness-critical code. All `jdk.incubator.vector`
references are confined to a nested `Simd` class, probed once at class-init
inside `catch (Throwable)`, so a JVM missing the module falls back to the
original scalar loop transparently instead of crashing.

**Modified:** `sgemmQ4KWeightStationary` / `sgemmQ5KWeightStationary` /
`sgemmQ8_0WeightStationary` in `LlamaTransformerHandler` now call
`VectorQuantKernels.dot(...)` in their inner accumulate loop; method
signatures and existing tests untouched. New `VectorQuantKernelsTest`
covering block sizes 32/256, non-lane-aligned tails, offsets, zero-length.

**Build/run plumbing:** root `pom.xml` (compiler args), `node/pom.xml`
(surefire `argLine`), `scripts/run.sh` / `run.bat`, `ClusterHarness.java`
(forked node JVMs), and all three production `java` launch points in
`scripts/aws/juno-deploy.sh` all get `--add-modules jdk.incubator.vector`.
`docs/agent-arch.txt` updated to document the new class.

Could not run `mvn compile`/`mvn test` in this environment — validated
read-only instead: XML well-formedness on both POMs, `bash -n` on the shell
scripts, and manual review of the Vector API call sites
(`FloatVector.fromArray`, `.fma`, `.reduceLanes`, `SPECIES.loopBound`)
against the JDK 25 API shape. **Not yet benchmarked on real hardware** — that
was Session 66.

---

## Status

**Session 64** — closed every architectural/scheduling gap between Juno's
vision-chat prefill and the reference engine's on the same laptop/model/quant, down to
one remaining, well-quantified problem: the CPU dequant/matmul kernels are
scalar Java, not SIMD. Benchmark: `POST /v1/vision/chat`, fixed 741-token
window (729 image patches + 11 text), `moondream2-q5_k.llamafile`, `./juno
local`, Intel i5-1240P, GPU off both sides. Reference engine on the same
box: ~30s to first token, ~36s total.

**Fixed this session:**
- Merge-conflict compile fixes from the Vision-I2T → release-0.1.2 merge
  (`LoraTrainableHandler` sgemm type mismatch, stale `vision/pom.xml` parent
  version, a stray `run.sh` merge artifact, a dropped `eosFilter.text()`
  call, a deleted-but-still-called `trainOnMasked`).
- **Vision encoder batching** (`VisionEncoder`): every linear layer went
  from one `sgemv` call per patch (~118K calls/image) to one batched `sgemm`
  call per layer. Vision encode dropped to ~33-53s and stayed there — no
  longer the bottleneck.
- **Phi2 batched prefill**: Phi2 had no `forwardBatch` override at all, so
  it silently fell back to 740 sequential single-token `forward()` calls.
  Added real batched prefill mirroring Llama/Phi3's existing pattern.
- **New Q5_K weight-stationary CPU kernel** (`sgemmQ5KWeightStationary`):
  even Llama's own "batched" dispatch only had true batched kernels for
  Q4_K/Q8_0 — Q5_K (this model's actual quant) fell through to a sequential
  per-row loop. Unit-tested against the existing per-row `matVec` oracle.
- **KV cache eviction leak**: `evict(requestId)` existed on every
  transformer handler but was unreachable from the pipeline layer, so every
  stateless request leaked its full per-layer KV arrays — caused an OOM on
  a second request. Fixed by adding the interface methods with
  correctness-preserving no-op defaults, cascaded through
  `LocalInferencePipeline`, `VisionAwareForwardPassHandler`,
  `FaultTolerantPipeline`, `GenerationLoop`. Known remaining gap:
  `ProcessPipelineClient`/`TensorParallelPipelineClient` (forked-JVM cluster
  mode) still no-op on `evict()`.
- **`ShardMap.evenSplit`**: `./juno local --nodes N` routed through
  `ShardPlanner`'s VRAM-aware greedy algorithm with a fabricated per-node
  VRAM figure, so node 0 always got almost the entire model (22/24 layers).
  Added an honest even-split method for local simulation — verified via
  per-node timing: 150s/8s/8s skew → even ~69s/67s/70s.
- **Attention parallelization** (`Phi2TransformerHandler`): the causal
  self-attention loop over 740 window positions was single-threaded.
  Parallelized with `IntStream.range(0, W).parallel()` since each `gqa()`
  call is independent — confirmed by measurement to drop attention from an
  estimated ~20-40s liability to 4.4s / 2.4% of prefill. **Known sibling
  gap, deliberately unfixed:** `LlamaTransformerHandler`/
  `Phi3TransformerHandler` have the same sequential loop, but their
  `gqaInto()` writes into a shared `ws.scores` scratch buffer — naive
  parallelization there would race. Needs its own fix before benchmarking
  non-Phi2 models locally.
- Per-layer timing instrumentation added to Phi2 (`qkvProj` /
  `rope+cacheWrite` / `attention` / `woProj+ffn+residuals`), mirroring what
  already existed for Llama — this is what produced the phase breakdown
  below.

**Measured breakdown** (24-layer sum, `elapsedMs=178,222.6`): `qkvProj`
66.3s (37.2%), `rope+cacheWrite` 1.2s (0.7%), `attention` 4.4s (2.4%),
`woProj+ffn+residuals` 106.2s (59.6%). **96.8% of remaining prefill time is
inside the batched Q5_K dequant/dot-product kernel.** FLOP sanity check on
just QKV: ~447 GFLOP in 66.3s ⇒ ~0.5 GFLOP/s per thread, squarely scalar-Java
territory against the reference engine's hand-vectorized 10-20+ GFLOP/s per core — the
gap fully explains the observed ~6x wall-clock difference.

Confirmed as *not* a bug: thread pool sizing (`ForkJoinPool.commonPool()` is
correct for local mode; the explicit parallelism flag is only for cluster
mode's forked JVMs).

**Next task, spec'd out for Session 65:** replace the scalar inner loops in
`sgemmQ{4K,5K,8_0}WeightStationary` with explicit Vector API SIMD, inside the
existing weight-stationary batching structure (don't replace it). Priority
order: Q8_0 first (simplest block layout, lowest risk, validates the JDK
module/build plumbing), then Q4_K, then Q5_K; `CpuMatVec`/vision path and
other scalar quant fallbacks are lower priority. First open question to
resolve before writing code: confirm the real target JDK's Vector API status
(`jdk.incubator.vector` vs finalized) — this session did not check it.

---

## Status

**Session 63** — vision encode accuracy fix on branch `47-vision`: SigLIP
vision towers (moondream2) were missing their post-encoder LayerNorm
entirely.

Commit `a5255d3`, titled "fixed some image scaling errors, something is
replying correctly now" — despite the commit message, the actual bug was
numerical, not geometric. `VisionEncoder` never applied `v.post_ln`.
CLIP/LLaVA mmproj files don't declare this tensor at all (CLIP's own
`post_layernorm` only touches the pooled CLS output, which LLaVA-style
callers never use), so its absence from the encoder was easy to miss — but
SigLIP (moondream2's vision tower) applies this LayerNorm to the *entire*
last hidden state before any downstream use, making it structurally
required there, not optional.

Without it, moondream2's patch embeddings were the raw, un-normalized final
transformer-block residual stream, with L2 norm up to ~70000, instead of
properly LayerNorm'd features — a magnitude blowup fully consistent with
the "sees the image but describes something nonsensical" failure mode this
branch had been chasing.

**Fix:** reads `v.post_ln.weight`/`v.post_ln.bias` when present
(`hasPostLn`) and applies the LayerNorm once after the last transformer
block, before the projector. Absence means skip the operation entirely —
deliberately *not* an identity-affine LayerNorm, which would still
normalize mean/variance and change CLIP/LLaVA's existing (correct)
behavior. CLIP/LLaVA mmproj files therefore see zero behavior change from
this fix. New `VisionEncoderTest` cases cover both the present and absent
tensor case.

---

## Status

**Session 62** — `47: Phi2Rope, image placeholder and more formatting for
phi2`: Phi2's own RoPE variant, plus vision-side formatting cleanup, ahead
of the first coherent moondream2 reply landed in Session 63.

**New `Phi2Rope`** (`node` module): Phi2 uses a **partial-rotary** RoPE
variant — only a configured fraction of `headDim` is actually rotated, the
remainder passed through unchanged — different from the full-rotary RoPE
`LlamaTransformerHandler`/`Phi3TransformerHandler` already implement, so it
couldn't reuse either existing implementation. New `Phi2RopeTest` pins down
the exact partial-rotation boundary.

`GgufReader` gained float-array metadata reading (new
`GgufReaderMetaFloatArrayTest`) so Phi2's rotary-fraction config comes
straight from GGUF metadata rather than being hardcoded.

`ChatTemplate` extended for Phi2's chat format; `VisionConfig`,
`ImagePatchEmbedder`, `LlavaHandlerFactory`, and
`VisionAwareForwardPassHandler` all received formatting/wiring adjustments
so the `<image>` placeholder token is handled consistently on the Phi2
path, not just Llama/Phi3. New `VisionConfigNormalizationTest`.

---

## Status

**Session 61** — `adding mm0OutDim to projection math to support phi2
vision`: extended `VisionEncoder`'s CLIP-only assumptions to also cover
SigLIP-family towers (moondream2), ahead of onboarding Phi2 vision proper.

`VisionEncoder`'s tensor-naming contract (javadoc and load-time
expectations) was CLIP/LLaVA-specific: `v.class_embd` always present,
`v.position_embd.weight` sized `numPatches+1` (CLS token included).
SigLIP models have no CLS token at all — `v.class_embd` is absent and
`v.position_embd.weight` is sized exactly `numPatches`. The encoder now
branches on tensor presence rather than assuming CLIP's layout
unconditionally.

`mm0OutDim` (the first projector layer's output width) is now read from
`mm.0.weight`'s own GGUF shape rather than assumed — consistent with this
branch's established policy (first applied to the projector's *second*
layer back in the mm.2-projector work) of trusting the tensor's own shape
over metadata fields that have proven unreliable across mmproj exports.

Two large reference documents were added under `docs/`
(`meta-juno-doc.md`/`.txt`) capturing the full architecture write-up this
branch had been accumulating — bulk documentation, no source-behavior
change.

---

## Status

**Session 60** — `.llamafile as vision archive`: models shipped as
`.llamafile` (Mozilla's self-contained model+runtime bundle) can now be
read directly as a vision model source, not just plain `.gguf`.

**New `LlamafileGgufIndex`** (`node` module): a `.llamafile` is a
self-executing archive with a GGUF payload appended after a Cosmopolitan
binary stub. This parses the container to locate and index the embedded
GGUF's tensors and metadata without needing a separately-extracted `.gguf`
file on disk. New `LlamafileGgufIndexTest` covers the container-parsing
logic directly.

`GgufReader` extended to open through this index transparently, so
downstream code doesn't need to know whether it's reading a bare GGUF or
one embedded in a llamafile. `LlavaHandlerFactory` updated so vision model
resolution accepts a `.llamafile` path wherever a `.gguf` path was
previously required. New `LlavaHandlerFactoryEmbeddedVisionTest` covers
loading vision tensors out of an embedded, llamafile-packaged GGUF
end-to-end.

This is the change that made `moondream2-q5_k.llamafile` — the model used
for every prefill benchmark in Sessions 64-67 — usable at all.

---

## Status

**Session 59** — `gguf-info mode and phi2 support added`: a standalone
GGUF-inspection CLI mode and the first Phi2 architecture support, added
together since getting Phi2 vision working at all needed the inspector
first.

**New `./juno gguf-info` subcommand** (`GgufInfoMain`, `juno-player`):
dumps a GGUF file's metadata keys and tensor list/shapes without loading a
full model or starting inference. Used throughout the rest of this branch
to inspect unfamiliar mmproj/model files before writing code against them
— this is the same tool Session 60 (main narrative numbering aside) later
used to catch the CLIP `use_gelu` metadata bug.

**New `Phi2TransformerHandler`** (`node` module, ~560 lines): first-cut
Phi2 architecture support — distinct attention, FFN, and norm wiring from
Llama/Phi3 — wired into `ForwardPassHandlerLoader`.

`ImagePatchEmbedder` and `VisionEncoder` extended for the patch-embedding
and encoder-config shapes this model family needs; `VisionAwareForwardPassHandler`
updated accordingly. Expanded `ImagePatchEmbedderTest` and
`VisionEncoderTest`.

---

## Status

**Session 58** — `vision replies random scene, missing context of pic`: the
zero-vector text-token bug. Image tokens carried real signal into the
model; every text token carried none.

`VisionAwareForwardPassHandler.buildWindowActivationsWithVision()` (and the
single-token `buildActivationWithVision()`) spliced real CLIP/SigLIP patch
vectors into image-token positions but left every **text**-token position
as an all-zero vector — meaning the entire prompt text (chat template, the
actual question, BOS) was invisible to the model; only the image patches
carried any signal at all. This explains the failure mode precisely:
grammatically-plausible output describing a plausible but unrelated scene,
since the only "real" input reaching the model was the image.

**Fix:** added `ForwardPassHandler.embedToken(int)` (default: throws
`UnsupportedOperationException`) so a decorator can ask the wrapped handler
for a single token's real embedding-table row. Implemented in
`LlamaTransformerHandler.embedToken()`, reusing the existing clamping
logic. Both vision-splicing methods now call
`textHandler.embedToken(tokenId)` for non-image positions instead of
leaving zero.

Updated the two existing `VisionAwareForwardPassHandlerBatchTest` cases
that had asserted the old, buggy zero-vector behavior (they'd now be
actively wrong), added a new single-token-path regression test, and added
direct `embedToken()` tests to
`LlamaTransformerHandlerEmbeddingsNodeActivationsTest`. The shared
`StubForwardPassHandler` test double gained a configurable deterministic
fake embedding.

---

## Status

**Session 57** — `vision finally working, but long and gives gbg reply`,
immediately followed same day by cleanup of an accidentally-committed debug
dump.

First commit where a `/v1/vision/chat` request ran end-to-end without
crashing or hanging and produced *some* reply text — output was still
long-winded and largely garbage at this point (this is the exact state
Session 58's zero-vector bug describes and fixes next). Touched
`GenerationLoop`, `ConsoleMain`, `LlamaTransformerHandler`; new
`LlamaTransformerHandlerEmbeddingsNodeActivationsTest`.

The commit accidentally included an 8700-line `diff.txt` — a leftover
debug artifact, not source — caught and deleted in the very next commit the
same day. No functional change in the cleanup itself; noted here only so
the file's brief appearance in history isn't mistaken for intentional
content later.

---

## Status

**Session 56** — `up`: internal refactor of the batched-prefill code paths
added in Session 55. No externally-visible behavior change.

`LlamaTransformerHandler` and `Phi3TransformerHandler`'s batched-prefill
methods (added in Session 55) were reworked for correctness and clarity
following self-review; `docs/batched-prefil.md` (the design doc from
Session 55) was extended with the implementation notes this pass produced.
No new public API surface; existing batched-prefill tests continued to
apply unchanged.

---

## Status

**Session 55** — `removed bytedeco from the docs and code to not confuse
assistants`, immediately followed by `batched prefill`: the batched-prefill
work that the later SIMD benchmark sessions (64-67) build directly on top
of was designed and implemented here.

Small cleanup first: stray `org.bytedeco` (JavaCPP) references removed
from docs and a couple of `node`/`master` test files. The project had
already moved off JavaCPP for its CUDA bindings well before this branch
started, but leftover mentions were confusing enough to warrant a
dedicated pass.

**Batched prefill**, planned in a new `docs/batched-prefil.md` design
document before any source change, then implemented: `GenerationLoop.generate()`
and `.generateBatch()` previously prefilled a prompt with a sequential
per-position loop, reallocating and copying a growing token-id slice on
every single position. New `PrefillMode` (`SINGLE`/`BATCH`), new
`BatchForwardRequest`/`BatchForwardResult` (`node` module), and real
batched `forwardBatch()` implementations added to
`LlamaTransformerHandler` and `Phi3TransformerHandler`. `CpuMatVec` gained
the batched `sgemm` this all runs on top of. New batched-aware
`LoraTrainableHandler` path. New tests: `PrefillModeTest`,
`ConsoleMainPrefillFlagTest`, `CpuMatVecSgemmTest`,
`VisionAwareForwardPassHandlerBatchTest`.

A `docs/TODO-VectorAPI.md` note was also added here, flagging future SIMD
work as a known follow-up — the same gap Sessions 65-67 eventually closed.

---

## Status

**Session 54** — `#47 model resolver, f16 weights support, stack-trace on
api error, tested on llava-phi-3-mini-f16.gguf llava-v1.5-7b-Q4_K.gguf`:
first real-model validation pass against two actual downloaded LLaVA GGUFs.

**New `ModelIdResolver`** (`registry` module) so `/v1/vision/chat` and the
OpenAI-compatible endpoints can resolve a requested model id against
what's actually loaded, rather than requiring an exact string match.

`LlamaTransformerHandler` gained F16 weight-tensor support (new
`LlamaTransformerHandlerF16MatVecTest`), needed once real F16 mmproj/model
files were tested against, not just quantized ones.

`InferenceApiServer`/`OpenAiChatHandler`/`VisionChatHandler` error paths
now surface a full stack trace on API error instead of swallowing it — this
is what made every subsequent bug in this branch (Sessions 57-63)
traceable to a specific line rather than a bare exception name.

First real-model test pass: `llava-phi-3-mini-f16.gguf` and
`llava-v1.5-7b-Q4_K.gguf`, both downloaded rather than synthetic fixtures.

---

## Status (continued)

**Session 53** — `#47 initial impl added, junits are passing`, preceded by
an unrelated fix, `#43 multiple issues with dots in offending blocks
fixed`: the start of the Vision-I2T branch.

Unrelated small fix first, landed just before this branch started: `#43`
fixed formatting issues with dots inside "offending blocks" in `run.bat`
and docs output; not vision-related, noted here only because it's the last
commit before the branch diverges from release-0.1.0.

**New `vision` Maven module**: `VisionConfig`, `VisionEncoder` (pure-Java
CLIP ViT-L/14 encoder reading GGUF mmproj weights), `ImagePatchEmbedder`,
`LlavaHandlerFactory`, `VisionAwareForwardPassHandler` (wraps a text
`ForwardPassHandler`, splices patch embeddings into image-token
positions), and `StubForwardPassHandler` (test double). New
`docs/Vision-I2T.md` design doc.

New `VisionChatHandler` (`juno-player`) and a `POST /v1/vision/chat` route
wired into `InferenceApiServer`/`ConsoleMain`.

Full unit-test coverage from day one for every new class
(`ImagePatchEmbedderTest`, `VisionAwareForwardPassHandlerTest`,
`VisionConfigTest`, `VisionEncoderTest`) — all passing at this commit, per
the commit message, though this is the scaffolding stage: no real GGUF
file had been tested against yet (that starts in Session 54).

**Session 52** — EU AI ACT Complience User transparency and AI disclosure.

InferenceApiServer.java; ConsoleMain.java and juno-api.yaml was updated with `The replies are generated by an AI system` water-mark.

##Status

**Session 51** — Documentation update: docs/ folder restructured as juno-documentation MyST Jupyter Book.
juno-documentation

The flat docs/ folder has been restructured into juno-documentation/, a standalone MyST-MD

Jupyter Book configured via myst.yml.

Content is organised into 11 parts and 54 chapters, each in its own .md file under part1/ through part11/. Navigation links (<- / ->) and a full Table of Contents in index.md cross-link every chapter.

All Mermaid diagrams are declared with the MyST {mermaid} directive where applicable and render natively in the built book and in any Mermaid-aware viewer.

A references.md back-matter table maps every chapter back to the originating file in docs/.

build.sh provides a one-command build (./build.sh); README.md documents prerequisites and the local preview workflow.

## Status

**Session 50** — `/train-file-qa`: multi-fact Q&A from a JSON file in one training loop; HTTP API.

### `/train-file-qa`

- REPL command loads a `.json` array of `{"Q","A"}` objects via `LoraQaFile`.
- Each pair expands to the same four chat-templated variants as `/train-qa`; all units
  train in one `trainOnUnits` pass with QA loss targets.
- `LoraTrainer.trainQaPairsUntilResult` for the programmatic multi-pair path.
- `LoraApiServer` — with `./juno lora --api-port N`: `POST /v1/lora/train-file-qa`
  (JSON body) and `POST /v1/lora/save` for curl workflows.
- Dropped verbose `[TRACE]` dump of formatted training text / token IDs on `/train-qa`.
- Docs: `docs/LoRA.md`, `docs/howto.md`.

---

## Status

**Session 49** — LoRA (complete): `--lora-microbatch` CLI/env + VRAM OOM auto-fallback.

### LoRA microbatch CLI and VRAM ladder

- `LoraMicrobatch` — `--lora-microbatch N` / `LORA_MICROBATCH` (default 8, range 1..128);
  applies `juno.lora.microbatch` before resident upload (no `JAVA_TOOL_OPTIONS` required).
- `LoraResidentUpload` — on FP32 microbatch VRAM OOM with half support: close, set
  microbatch=1, retry FP16 once; further OOM uses existing auto→CPU / gpu fail-closed policy.
- Wired through `LoraCliOptions`, `LoraTrainingConfig`, `ConsoleMain`, `LoraTrainer`,
  `scripts/run.sh` / `run.bat`, and all three LoRA training handlers.
- Docs: `docs/LoRA.md`, `docs/howto.md`, `docs/performance.md`, `docs/agent-arch.txt`.

---

## Status

**Session 48** — LoRA (complete): microbatch GEMM + published GPU speed gates.

### LoRA GPU microbatch and product gates

- `GpuBlasOps` / `DeviceActivationBatch` — FP32 `cublasSgemm_v2` / `rocblas_sgemm` microbatch
  for frozen forward and transpose; CPU oracle `CpuFrozenBatchOps`.
- Default `juno.lora.microbatch=8` uploads FP32 resident weights and batches linears across
  positions in `LoraTrainableHandler.computeGradients` (host adapters / Adam unchanged).
- `LoraTrainableHandlerGpuBackwardTest` — CPU↔GPU loss/grad parity + TinyLlama speed gates
  (GTX 1080: **~14× e2e**, **~11× backward** vs CPU).
- Docs may describe production **GPU LoRA training** as frozen batched GPU + host adapters;
  device-resident adapters / GPU Adam remain deferred (not required after intensity proof).
- `--lora-train-device` and LLaMA/Qwen2 timing subsets remain as in Session 46 (`transferMs` still 0).

---

## Status

**Session 47** — LoRA (complete): multi-arch GPU residency + production gates.

### LoRA multi-arch GPU residency

- `LoraResidentWeights` — shared upload / close / VRAM-OOM fallback / matVec+transpose routing.
- `LoraTrainableHandler` refactored onto the helper (LLaMA-family / Qwen2 unchanged behavior).
- `Phi3LoraTrainableHandler` / `Qwen3LoraTrainableHandler` upload physical fused (Phi) or dense
  (Qwen3) projections when `--lora-train-device` resolves to a `GpuMatVec`; CPU fallback preserved.
- Gated live LoRA smokes (`LoraLiveSmokeTest`) for TinyLlama / Qwen2.5 / Phi-3.5 / dense Qwen3 fixtures.
- `EosOutputFilter` — hold back / strip turn-end markers (`</s>`, `<|end|>`, `<|im_end|>`, …) so
  `/train-qa` completions never stream into REPL or `GenerationResult` text (all LoRA chat templates).
- DoRA: correctness-complete, **not** production-perf-gated (prefer LoRA/rsLoRA for large all-linear jobs).
- LoRA JFR metrics marked **complete** (programmatic `--jfr`, mode identity, extractor, docs).
- QA-LoRA held-out research / quality matrix remains **deferred**; exact K-quant QA-LoRA merge unsupported.

---

## Status

**Session 46** — LoRA GPU training (start, completed in Session 48): `--lora-train-device` productization.

### LoRA GPU train-device

- `--lora-train-device auto|gpu|cpu` / `LORA_TRAIN_DEVICE` (default **auto**).
- `LoraTrainDevice` — MatVec selection; `gpu` fails closed without CUDA/ROCm; `cpu` forces `CpuMatVec`.
- `LoraTrainer` / LoRA REPL honor the mode; JFR `trainDevice` is the resolved label (`cpu`/`cuda`/`rocm`).
- `LoraStepTiming` — fills `frozenForwardMs` / `frozenTransposeBackwardMs` / `adapterBackwardMs` /
  `attentionNonlinearMs` on `juno.LoraTrainStep` from LLaMA/Qwen2 handler instrumentation (`transferMs` still 0 until H2D counters).
- Microbatch / parity IT / speed gates: completed in Session 48.

---

## Status

**Session 45** — LoRA: train-file scheduling and corpus caps.

### LoRA train-file scheduling

- `--lora-chunk-tokens` / `LORA_CHUNK_TOKENS` (default **32**; recommend **128** for large `/train-file`).
- `--lora-max-train-tokens` / `LORA_MAX_TRAIN_TOKENS` (`0` = unlimited): seeded whole-chunk subsample of supervised prediction tokens.
- `/train` and `/train-file` use document-level `TrainUnit`s; chunking happens inside `LoraTrainingLoop`.
- `LoraCorpusLimit` helper; docs/help no longer claim a silent 128 default.

---

## Status

**Session 44** — LoRA training progress bar (loss → target).

- `LoraTrainProgressBar` — percent from pass-2 baseline loss toward `--lora-loss-target-*`; max-iters not used.
- ETA from loss-improvement rate since baseline; final frame ETA `0s` when the run ends.

---

## Status

**Session 43** — LoRA: multi-architecture training (CPU oracle).

### LoRA multi-architecture

- `LoraTrainingHandler` / `LoraTrainingHandlerFactory` — explicit allowlist by `general.architecture`.
- `LoraModelLayout` / `LoraProjectionBinding` — logical keys → physical GGUF tensors (Phi fused slices).
- Handlers: LLaMA-family (`LoraTrainableHandler`), `Qwen2LoraTrainableHandler` (frozen QKV biases),
  `Phi3LoraTrainableHandler` (fused QKV/gate-up + NeoX RoPE), `Qwen3LoraTrainableHandler`
  (per-head Q/K RMSNorm, `qDim`).
- `LoraMerge` layout-aware multi-adapter fused-slice F32 patching for Phi-3.
- Rejected for LoRA: `qwen3moe`, `qwen35`, `gemma`, unknown.
- Qwen3 `/train-qa` template parity with empty `<think>` block.

---

## Status

**Session 42** — LoRA REPL UX + WebUI model dropdown.

- `/reset` deletes the `.lora` checkpoint (no overwrite save); memory reset + chat history clear unchanged.
- LoRA banner and chat footer show sampling `temperature` (and top-k / top-p on the banner).
- Default LoRA training log is a compact progress bar; `--verbose` / `-v` restores full `[TRACE]` / per-pass lines.
- WebUI model dropdown parses OpenAI `GET /v1/models` (`data` / `id` / `x_juno_*`) so names appear again.

---

## Status

**Session 41** — LoRA (complete): JFR metrics for all adapter modes and operations.

### LoRA JFR metrics

- Programmatic LoRA `--jfr` lifecycle matches local mode (`jdk.jfr.Recording` + auto-extract `target/metrics/metrics.json` on exit). Launchers pass `--jfr` as an app arg (no `-XX:StartFlightRecording` for LoRA).
- `LoraMetricsIdentity` — CLI vocabulary tags (`lora` / `rslora` / `dora` / `qa-lora`) on train, validation, merge, norm-refresh, playback, and checkpoint events.
- New events: `juno.LoraNormRefresh`, `juno.LoraMerge`, `juno.LoraPlayback`, `juno.LoraCheckpoint`.
- `JfrMetricsExtractor` aggregates train/validation/merge/DoRA-refresh/playback series with guarded field reads (older recordings still extract).

---

## Status

**Session 40** — LoRA (complete implementation): QA-LoRA + merge policies.

### LoRA QA-LoRA and quantized merge

- Gate A codecs retained: `QuantizationLayout`, `GgufQuantCodec` / `GgufKQuantCodec` (`juno-kquant-v1`), `QuantizedMergeMetrics`.
- `QaLoraAdapter` — sum-pool grouped A (`rank×groupCount`) + B; dense-expansion oracle and finite-difference tests.
- `AdapterAlgorithm`, `MergeCapability` (`SIDECAR_ONLY` / `F32_PRESERVE` / `SOURCE_TYPE_PROJECTED`; `EXACT_AFFINE` rejected for K-quants).
- Checkpoint v2: QA entries store `groupWidth` before A, QA-LoRA extension blob (algorithm, pooling, ggml type, encoder id, merge policy); v1 export rejected for QA-LoRA.
- `QaLoraInitializer` — group width from actual tensor GGML type (Q4_K/Q5_K→32, Q6_K→16); fingerprints verified on load.
- Training/playback: `LoraTrainableHandler`, Adam, gradients, CLI `--lora-mode qa-lora`, `--lora-group-width`, `--lora-merge`.
- `LoraMerge` — F32 preserve (default) and explicit `SOURCE_TYPE_PROJECTED` requantization with per-tensor metrics; zero-delta copies raw bytes; never silent exact→projected fallback.
- Exact K-quant QA-LoRA zero-point merge remains **no-go**. Full held-out experiment matrix / deployment quality gates are research follow-ups; sidecar + F32 stay production-safe.

---

## Status

**Session 39** — LoRA (start): shared GGUF K-quant codec layer.

### LoRA QA-LoRA / quantized merge foundations

- `QuantizationLayout` — Q4_K / Q5_K / Q6_K geometry (block/sub-block width, affine vs symmetric).
- `GgufKQuantCodec` / `GgufQuantCodec` — versioned encoder id `juno-kquant-v1`; decode matches reference goldens; encode moved out of `LoraMerge`.
- `QuantizedMergeMetrics` — RMSE, max error, delta-retention helpers for projected merge.
- `GgufReader` and `LlamaTransformerHandler.dequantize` delegate K-quant decode to the shared codec; fused matVec paths unchanged for performance.
- No-op path: `copyRawUnchanged` — decode/re-encode must not be used for byte-identical preservation.
- Non-closure tests: Q6_K additive shift and Q4_K nested-scale offset are not exact (exact K-merge remains no-go).
- Next: grouped QA-LoRA math (Gate B), merge capability policy, then projected merge experiments.

---

## Status

**Session 38** — LoRA (start): resident transpose primitives and baseline instrumentation.

### LoRA GPU training foundations

- Vendor-neutral `GpuBindings.opNoTranspose()` (CUDA `CUBLAS_OP_N=0`, ROCm `rocblas_operation_none=111`).
- `GpuMatVec.sgemvTranspose` for resident FP32/FP16 `W^T * g` (same row-major buffer as forward `OP_T`).
- `ResidentWeightMatrix` + `LoraTrainableHandler` routes frozen forward and transpose backward through resident GPU weights when uploaded (`supportsHalfResident` FP16 or FP32 fallback).
- JFR backend labels: `*-resident-transpose` / `*-resident-fp16-transpose`.
- `LoraTrainEvent` fields for frozen forward/transpose, attention/nonlinear, adapter backward, and transfer (filled when finer instrumentation lands).
- GPU adjoint tests: `CudaMatVecTransposeTest`, `RocmMatVecTransposeTest` (`GpuMatVecTransposeContractTest`).
- Baseline section in `docs/performance.md` — hybrid path is not yet marketed as production GPU training.
- `--lora-train-device` shipped in Session 46; CPU/GPU gradient parity IT and speed gates remain open.
- Fix: `LoraAdapterSet.resetFrom` (REPL `/reset`) bumps DoRA cache generation so inference drops trained magnitude coefficients.
- Fix: `/reset` also clears REPL chat history and rotates the session id — otherwise multi-turn context still contains the memorized answers.

---

## Status

**Session 37** — LoRA (phase 1–2): rsLoRA, Kaiming, checkpoint v2, DoRA.

### LoRA advanced adapters

- Explicit adapter metadata: `LoraAdapterConfig` with `LoraScaling`, `LoraInitialization`, `LoraMode`.
- rsLoRA scale `alpha/√rank`; PEFT-compatible Kaiming-uniform A init (legacy-normal retained for compatibility overloads).
- Checkpoint version 2 (length-delimited) with declared alpha, scaling, init, mode, optional DoRA magnitude and base-tensor fingerprints; v1 still loads.
- Canonical detached-norm DoRA (`DoraMagnitude`, `DoraProjection`); magnitude is an AdamW parameter group with decay off.
- `DoraInitializer` builds magnitudes/fingerprints from GGUF dequant; merge applies LoRA/rsLoRA/DoRA formulas to F32.
- CLI/env: `--lora-mode`, `--lora-scaling`, `--lora-init` (`LORA_MODE`, `LORA_SCALING`, `LORA_INIT`).
- DoRA norm-refresh is correctness-complete but **not** production-perf-gated; prefer standard
  LoRA/rsLoRA for large all-linear jobs until a measured refresh budget exists.

---

## Status

**Session 36** — LoRA: schedules, AdamW, dropout, validation, and LoRA+.

### LoRA training quality

- Warmup/cosine and constant learning-rate schedules (`--lora-lr-schedule`, `--lora-warmup-steps`, `--lora-min-lr`).
- True A-only decoupled AdamW (`--lora-weight-decay`); moments see raw gradients only. Numerical trajectories change vs coupled L2; checkpoints remain compatible.
- LoRA+ parameter groups: A uses scheduled LR, B uses `LR * --lora-plus-ratio` (default `1.0` = ordinary behavior).
- Deterministic train-only inverted dropout (`--lora-dropout`, `--lora-seed`); inference and validation stay dropout-free.
- Forward-only `evaluateLoss`; held-out validation split with patience/min-delta and best-weight restore (`--lora-validation-*`).
- Shared `LoraTrainingLoop` orchestration for REPL and `LoraTrainer`; Q&A variants are hold-out units.
- JFR `LoraTrainStep` carries A/B LR, LoRA+ ratio, and dropout; optional `LoraValidation` event.

---

## Status

**Session 35** — LoRA: projection coverage, token-weighted accumulation, and clipping.

### LoRA correctness foundation

- Configurable projection targets: `qv` (default), `all` / `all-linear`, or comma-separated keys (`wq,wk,wv,wo,wgate,wup,wdown`).
- Complete forward/backward for all seven dense linear projections, including current-position K and inverse-RoPE on Q and K.
- `computeGradients` separated from optimizer updates; token-weighted gradient accumulation across chunks.
- Global L2 gradient clipping after prediction-count normalization (`--lora-max-grad-norm`; `0` disables clip).
- Builder-based `LoraTrainingConfig` and `LoraTrainer.open(..., config)`; legacy overload keeps qv, accum=1, clipping off.
- Architecture gate: Phi-3 / Qwen3 / Qwen3-MoE rejected for LoRA (dense LLaMA-family required).
- `/reset` reinitialises A and B from the selected target config (not B-only zeroing).
- Merge maps all seven projections via `LoraProjection`; adapted tensors remain F32.
- Terminology: LoRA on a quantized GGUF base (not QLoRA).

---

## Status

**Session 34** — Windows launcher fixed: `run.bat` and `juno.bat` fully functional on Windows.

### Windows launcher (`scripts/run.bat`, `juno.bat`)

All subcommands (`cluster`, `local`, `lora`, `merge`, `test`) and flags are now working on Windows.

**Root cause fixes:**

- **JAR name mismatch.** `run.bat` referenced `juno-player.jar` and `juno-master.jar` — names that Maven never produces. The actual artifacts are `juno-player-<version>-shaded.jar` and `juno-master-<version>.jar`. Fixed by reading the project version from `pom.xml` at startup using `findstr` and constructing the correct paths dynamically.

- **Java version detection hang.** CMD cannot redirect `stderr` in a pipeline (`2>&1`) reliably inside a `for /f` loop when delayed expansion is active. `java -version` writes to stderr and the output was silently lost, leaving `JAVAVER_RAW` undefined. Fixed by capturing `java -version 2> tmpfile` to a temp file and reading the file with `for /f`.

- **`find_java` nested-if failure.** Nested `if ... (if ... (...))` blocks are not reliable in CMD with `setlocal enabledelayedexpansion`. Replaced with a flat goto-based structure (`find_java_where` label).

- **Infinite loop on empty argument.** In argument-parsing loops, `if exist "%~1"` on an empty `%~1` expands to `if exist ""` which matches the current directory (always true), causing an infinite loop. Fixed by guarding with `if not "%~1"==""` before the `if exist` check in the `cluster`, `local`, `lora`, and `test` parsers.

- **JFR block inside `if not ... (for ...)` silently skipped.** CMD does not support a `for` command inside an `if` parenthesized block when delayed expansion is on. Replaced with a goto-based pattern (`lora_jfr_skip` / `test_jfr_skip` labels).

**Documentation updated:**

- `README.md` — Windows launcher note in section 2.2, Windows requirements paragraph, `juno.bat` references for `merge`.
- `docs/howto.md` — Windows note at top; Windows command-prompt examples added to every subcommand section (`local`, `cluster`, `lora`, `merge`) and Build and Test.

---

## Status

**Session 33** — Model support documentation: Phi-3 supported; Gemma, Qwen 2 / Qwen3 / Qwen3.5 under development.

### Supported model status (docs)

User-facing docs now state a single, consistent model-support policy:

| Family | `general.architecture` | Status |
|--------|------------------------|--------|
| LLaMA, Mistral, TinyLlama, … | `llama`, `mistral`, … | Supported via `LlamaTransformerHandler` |
| Phi-3 / Phi-3.5 | `phi3` | **Supported** via `Phi3TransformerHandler` |
| Gemma | `gemma` | **Under development** (`LlamaTransformerHandler` + `gemma` template) |
| Qwen 2 / 2.5 | `qwen2` | **Under development** (Llama handler + QKV bias groundwork) |
| Qwen3 dense | `qwen3` | **Under development** (`Qwen3TransformerHandler` in progress) |
| Qwen3-MoE | `qwen3moe` | **Under development** (`Qwen3MoeTransformerHandler` in progress) |
| Qwen3.5 | `qwen35` | **Under development** (hybrid DeltaNet; separate handler) |

**Updated files:**

- **`README.md`**, **`RELEASE_NOTES.md`** — Supported models section
- **`docs/arch.md`** — handler routing and tokenizer notes
- **`docs/features.md`**, **`docs/howto.md`**, **`docs/LoRA.md`** — Phi-3 OK for inference; Gemma and Qwen paths not production-ready; LoRA still LLaMA-family (+ Phi-3 template detection)
- **`docs/phi3-inference-handoff.md`** — status set to supported (retains debug handoff notes)
- **`docs/model_support_summary_972ab30f.plan.md`** — roadmap, dispatch table, chat matrix, gaps, decisions log

**Policy:** Phi-3 is production-ready in docs and validation (local + cluster). Gemma and all Qwen families remain under development until dedicated validation lands.

---

## Status

**Session 32** — ROCm/HIP backend for AMD GPU inference via Panama FFI.

### AMD GPU support (ROCm/HIP + rocBLAS)

Full first-class AMD GPU support alongside the existing NVIDIA CUDA backend. The GPU
abstraction layer auto-selects CUDA > ROCm > CPU at startup with no configuration required.
Tested on AMD Radeon RX 7900 XT (gfx1100, ROCm 7.2.x).

**New production classes (`node` module):**

- **`GpuBindings`** — vendor-neutral interface implemented by `CudaBindings` and `RocmBindings`.
  Exposes all device runtime and BLAS handles as `MethodHandle` accessors, shared constants
  (`H2D`, `D2H`, `STREAM_NON_BLOCKING`), and static helpers (`check`, `callInt`, `loadLibrary`,
  `bind`). Static helpers eliminate per-implementation boilerplate.
- **`GpuMatVec`** — sealed interface (`permits CudaMatVec, RocmMatVec`) extending `MatVec`.
  Exposes `upload(float[], int, int)` and `uploadHalf(float[], int, int)` so transformer
  handlers depend on the GPU abstraction rather than a concrete vendor class.
- **`RocmBindings`** — Panama FFI downcall handles for `libamdhip64.so` and `librocblas.so`.
  Pre-binds `hipHostMalloc flags=0` via `MethodHandles.insertArguments` to match the
  `cudaMallocHost` arity visible to all callers. Key ROCm constants: `opTranspose()=112`
  (`rocblas_operation_transpose`), `hipDeviceProp_t` sizeof=1472, name@0, totalGlobalMem@288
  (measured from ROCm 7.2.x headers, Linux x86_64).
- **`RocmAvailability`** — HIP device detection: `isAvailable()`, `deviceCount()`,
  `deviceName(int)`, `vramBytes(int)`. Mirrors `CudaAvailability` in structure.
- **`RocmMatVec`** — `MatVec` / `GpuMatVec` implementation backed by `rocblas_sgemv` (FP32)
  and `rocblas_hssgemv_strided_batched` (FP16). Three compute paths:
  - Host FP32: temporary device buffers per call; synchronous H2D → kernel → D2H.
  - Device-resident FP32 (`DeviceFloatMatrix`): per-thread scratch for x/y; async stream copies.
  - Device-resident FP16 (`DeviceHalfMatrix`): x converted FP16 in off-heap arena; FP32 accumulation.
  Off-heap `Arena.ofConfined()` staging for all H2D/D2H copies — required by Java 25 Panama
  (heap segments rejected by native downcalls).
- **`MatVecBackend`** — enum replacing ad-hoc string literals for the `juno.MatVec.backend` JFR
  dimension. Values: `CPU`, `CUDA`, `CUDA_RESIDENT`, `CUDA_RESIDENT_FP16`, `ROCM`,
  `ROCM_RESIDENT`, `ROCM_RESIDENT_FP16`. Label strings are part of the JFR contract and unchanged.

**Modified production classes:**

- **`GpuContext`** — refactored from CUDA-only to backend-agnostic. Adds `GpuBindings bindings`
  field, `bindings()` accessor, `selectBindings()` (CUDA → ROCm priority order with
  `-Djuno.gpu.backend=cuda|rocm|auto` override), `createMatVec()` factory, `backendLabel()`
  delegate. `close()` uses `bindings.cublasDestroy()` instead of hardcoded CUDA call.
  Private `deviceName()` and `deviceVram()` helpers use `GpuBindings` struct-offset accessors.
- **`CudaBindings`** — adds `implements GpuBindings`; 20 accessor methods expose the existing
  `MethodHandle` fields to vendor-neutral callers. Zero existing fields or constants removed.
- **`CudaAvailability`** — field-access calls updated to use `CudaBindings.instance()` accessor
  methods (`PROP_NAME_OFFSET` → `instance().PROP_NAME_OFFSET`, etc.).
- **`CudaMatVec`** — implements `GpuMatVec` (was `MatVec`); `upload` / `uploadHalf` made public
  with `@Override`; backend labels replaced by `MatVecBackend` enum calls.
- **`DeviceFloatMatrix` / `DeviceHalfMatrix`** — direct `CudaBindings.instance()` field access
  replaced by `GpuContext#bindings()` method calls (`GpuBindings`). Both classes now work
  identically on CUDA and ROCm. `DeviceHalfMatrix` caches `gpu = ctx.bindings()` at construction.
- **`LlamaTransformerHandler`** — `instanceof CudaMatVec` → `instanceof GpuMatVec` for weight
  upload gate; `cudaMalloc` OOM message check extended to also catch `hipMalloc`;
  `matVecQuantBackendLabel(int)` → `matVecQuantBackend(int)` returns `MatVecBackend.CPU`.
- **`Phi3TransformerHandler`** — same `instanceof` fix; OOM check extended to `hipMalloc`.
- **`LoraTrainableHandler`** — same `instanceof` fix.
- **`ForwardPassHandlerLoader`** — `pickMatVec` checks both `CudaAvailability` and
  `RocmAvailability`; device count query reads from the available backend; `GpuContext.shared(dev).createMatVec()` replaces `new CudaMatVec(...)`.
- **`EmbeddedNodeServer`** — uses `gpuContext.createMatVec()` and `gpuContext.backendLabel()`
  for log messages.
- **`ConsoleMain` / `JunoPlayer`** — `new CudaMatVec(gpuCtx)` → `gpuCtx.createMatVec()`.
- **`MatVecEvent`** — adds `backend(MatVecBackend)` setter to avoid hand-written label strings
  at call sites; public `String backend` field kept for JFR contract.

**New tests (55 total, 0 failures on RX 7900 XT):**

- `RocmMatVecTest` (30) — extends `MatVecBackendContractTest` for full API parity; correctness
  vs CPU reference at 2048×2048, 5632×2048, 32000×2048; trivial known-value cases;
  4-thread concurrent safety; throughput sanity.
- `RocmAvailabilityTest` (8) — device detection present/absent; name format; VRAM bounds;
  out-of-range index fallbacks.
- `GpuContextTest` +5 `@Tag(rocm)` — ROCm context lifecycle, backend priority,
  `createMatVec` factory, shared singleton, system-property override.
- `ForwardPassHandlerLoaderSelectBackendTest` +2 `@Tag(rocm)` — `RocmMatVec` routing,
  process-wide `GpuContext.shared(0)` reuse.
- `ForwardPassHandlerLoaderSelectLoraBackendTest` +1 `@Tag(rocm)` — LoRA routing on ROCm.
- `MatVecQuantizedBackendLabelTest` — updated to use `MatVecBackend` enum constants.

Run ROCm-tagged tests:
```bash
mvn test -pl node -Dgroups=rocm
```

**Performance (RX 7900 XT, ROCm 7.2.x):**

| Shape | Path | Time (5 runs) |
|-------|------|--------------|
| 32000×2048 | `rocblas_sgemv` host FP32 | 408 ms |

All existing 194 unit tests pass unchanged.

---

## Status

**Session 31** — Panama FFI for Juno math: JavaCPP / bytedeco removed, CUDA bindings rewritten with `java.lang.foreign`.

### Panama FFI GPU bindings (`node` module)

The entire CUDA bridge has been rewritten using the Java 25 Panama Foreign Function & Memory API
(`java.lang.foreign.Linker`, `SymbolLookup`, `MemorySegment`, `Arena`). The `org.bytedeco:cuda-platform`
dependency has been removed from `node/pom.xml`.

**New production class:**

- **`CudaBindings`** — Panama FFI downcall handles for `libcudart.so.12` and `libcublas.so.12`.
  Resolves all CUDA Runtime and cuBLAS symbols once at class-init time via `Linker` and
  `SymbolLookup`; resulting `MethodHandle` instances are thread-safe with zero per-call Java overhead.
  Exposes: `cudaGetDeviceCount`, `cudaGetDeviceProperties`, `cudaSetDevice`, `cudaMalloc`,
  `cudaFree`, `cudaMallocHost`, `cudaFreeHost`, `cudaMemcpy`, `cudaMemcpyAsync`,
  `cudaStreamCreateWithFlags`, `cudaStreamSynchronize`, `cudaStreamDestroy`,
  `cublasCreate`, `cublasDestroy`, `cublasSetStream`, `cublasSetPointerMode`,
  `cublasSgemv`, `cublasHSSgemvStridedBatched`.
  `cudaDeviceProp` struct-offset constants (`DEVICE_PROP_BYTES=1512`, `PROP_NAME_OFFSET=0`,
  `PROP_TOTAL_MEM_OFFSET=288`) measured from CUDA 12.x headers on Linux x86_64.
  Singleton init: `CudaBindings.instance()` / `CudaBindings.isAvailable()`.

**Modified production classes:**

- **`CudaMatVec`** — all JNI / JavaCPP call sites replaced with `CudaBindings` downcall handles.
  Native memory managed exclusively via `MemorySegment` and `Arena`. Device weight matrices
  (`DeviceFloatMatrix`, `DeviceHalfMatrix`) held resident; `MemorySegment` passed directly to
  cuBLAS as `ADDRESS` — zero H2D copy per token. Per-thread `Fp32Scratch` / `Fp16Scratch`
  scratch on device grown lazily and reused. FP16 x staging packed with `Float.floatToFloat16`
  into a confined off-heap arena in the hot path.
- **`GpuContext`** — cuBLAS handle stored as `MemorySegment` (opaque `cublasHandle_t`); created
  and destroyed via `CudaBindings`. `cublasSerializationLock()` serializes stream-binding and
  kernel submission on the shared handle. `shared(int)` returns a process-wide singleton per
  device index.
- **`DeviceFloatMatrix`** — device memory allocated via `CudaBindings.deviceMalloc`; backing
  `MemorySegment` sized to `rows * cols * 4` bytes; H2D via synchronous `cudaMemcpy`.
- **`DeviceHalfMatrix`** — same pattern; FP16 x staging via confined arena; `MemorySegment.ofArray`
  pins heap array for duration of downcall.
- **`CudaAvailability`** — device detection updated to use `CudaBindings` downcall handles.

**`node/pom.xml`:** `org.bytedeco:cuda-platform` dependency removed.
`maven-surefire-plugin` `argLine` updated: `--enable-native-access=ALL-UNNAMED`,
`--add-opens java.base/java.lang=ALL-UNNAMED`, `--add-opens java.base/java.nio=ALL-UNNAMED`.

**New test: `CudaBindingsTest`** — two scenarios:
- CUDA present (`@Tag("gpu")`): every `MethodHandle` non-null, singleton loads cleanly.
- CUDA absent (CPU-only CI): `isAvailable()` returns false, `instance()` throws `IllegalStateException`.

Run GPU-tagged tests: `mvn test -Dgroups=gpu -pl node`

All existing tests pass unchanged.

---

## Status

**Session 30** — Maven Central publish configuration.

### Maven Central publish (`pom.xml`, all module POMs)

All modules configured for publishing to `central.sonatype.org` via the Central Portal publisher.
Version set to `0.1.0-RC` across root POM and `juno-bom`.

**Changes:**

- **`maven-source-plugin 3.3.1`** — `attach-sources` execution at `verify` phase; produces `-sources.jar`
  required by Maven Central.
- **`maven-javadoc-plugin 3.11.2`** — `attach-javadocs` execution at `verify` phase; `doclint=none`,
  `failOnError=false`; produces `-javadoc.jar` required by Maven Central.
- **`maven-gpg-plugin`** — `sign-release` execution moved from `verify` to `install` phase so
  sources and Javadoc jars are already attached before signing. `--pinentry-mode loopback`
  added to `gpgArguments` to allow `-Dgpg.passphrase=...` without a GUI pinentry agent.
- **`distributionManagement`** — `<repository>` and `<snapshotRepository>` wired to
  `central.sonatype.org` Central Portal publisher endpoint.
- **Developer / SCM metadata** — `<organization>Machine Learning Cabinet</organization>`,
  `<organizationUrl>https://ml.cab/</organizationUrl>`, SCM tag updated to `v0.1.0-RC`.
- **All module POMs** — publish config consolidated into root POM; per-module boilerplate removed.

---

## Status

**Session 29** — OpenAI-compatible REST API (`POST /v1/chat/completions`, `GET /v1/models`).

### OpenAI-compatible API

Any client that speaks the OpenAI Chat Completions wire format — LangChain, LlamaIndex,
LiteLLM, the OpenAI Python/Node SDKs, or any internal tool built against `openai.*` — works
against Juno with a single base-URL change. No prompt reformatting, no adapter library, no
glue code.

**New classes (coordinator module):**

- **`OpenAiAdapter`** — pure static mapping helpers between Juno internals and the OpenAI wire
  format: `repetitionPenaltyFromFrequencyPenalty(float)` (OpenAI −2..2 range → Juno ≥1),
  `validateCompletionsN(Integer)` (rejects n ≠ 1), `toOpenAiFinishReason(StopReason)` (`stop`
  / `length` / `error`), and `chatCompletionId(String)` (`chatcmpl-` + compact UUID).
- **`OpenAiChatHandler`** — Javalin handler class owning three endpoints:
  - `POST /v1/chat/completions` — deserialises `OaiChatCompletionRequest` (Jackson,
    `@JsonIgnoreProperties(ignoreUnknown = true)`), validates `n` and `messages`, builds an
    `InferenceRequest` + `SamplingParams`, then dispatches to either
    `scheduler.submitAndWait()` (blocking, returns `ChatCompletion` JSON) or
    `scheduler.submit()` (streaming, writes `text/event-stream` chunks terminated by
    `data: [DONE]`).
  - `GET /v1/models` — filters `ModelRegistry` to `LOADED` status, wraps each
    `ModelDescriptor` in an OpenAI `Model` object with `x_juno_*` extension fields.
  - `GET /v1/models/{modelId}` — single-model lookup; 404 when absent.

**Modified: `InferenceApiServer`** — constructs `OpenAiChatHandler` in the constructor
(passing the latency callback so `HealthReporter` still records P99). Routes
`POST /v1/chat/completions` and `GET /v1/models[/{modelId}]` to the handler.
The existing `POST /v1/inference` and `POST /v1/inference/stream` endpoints are untouched.

**Modified: `ConsoleMain`** (`juno-player` module) — `--api-port N` flag starts a
`RequestScheduler` + `InferenceApiServer` alongside the existing REPL in both `local` and
cluster modes. A virtual-thread shutdown hook calls `apiServer.stop()` on JVM exit.
`buildLocalModelRegistry()` populates a `ModelRegistry` from the in-process `LlamaConfig` so
`GET /v1/models` returns the loaded model immediately.

**Modified: `scripts/run.sh`** — `--api-port N` flag wired into both `cmd_local()` and
`cmd_cluster()`. Environment override: `API_PORT`.

**New file: `api/src/main/resources/juno-api.yaml`** — OpenAPI 3.0.3 spec for the public
client-facing API. Documents all request fields with their Juno internal mappings, the SSE
chunk event sequence, Juno extension fields (`x_juno_priority`, `x_juno_session_id`,
`x_juno_top_k`, `x_juno_latency_ms`, `x_juno_retry_after_ms`, `x_juno_queue_depth`), and
all error codes.

**New test: `OpenAiAdapterTest`** — unit tests for all four mapping helpers.

**Field mapping summary (request):**

| OpenAI field | Juno internal | Notes |
|---|---|---|
| `model` | `modelId` | First loaded model if omitted |
| `messages[].role` / `.content` | `ChatMessage` | Text only; images not supported |
| `temperature` | `SamplingParams.temperature` | 0.0–2.0; default 0.7 |
| `top_p` | `SamplingParams.topP` | 0.0–1.0; default 0.9 |
| `max_completion_tokens` | `SamplingParams.maxTokens` | 1–32768; default 200 |
| `max_tokens` | `SamplingParams.maxTokens` | Deprecated alias |
| `frequency_penalty` | `SamplingParams.repetitionPenalty` | `1 + max(0, fp/2)` |
| `stream` | route selection | false → blocking JSON; true → SSE |
| `n` | — | Only 1 is accepted; other values → 400 |
| `stop`, `presence_penalty`, `logit_bias`, `user`, `seed` | — | Silently ignored |
| `x_juno_priority` | `RequestPriority` | HIGH / NORMAL / LOW |
| `x_juno_session_id` | `InferenceRequest.sessionId` | Enables KV-cache reuse across turns |
| `x_juno_top_k` | `SamplingParams.topK` | 0 = disabled; default 50 |

All modules compile. All existing tests pass. `OpenAiAdapterTest` (4 assertions) passes.

---

## Status

**Session 28** — Health dashboard: CPU load metric, role-conditional secondary metric, node throughput.

### Health dashboard fixes

**Fix 1 — `temperatureCelsius` → `cpuLoad`.**
`/sys/class/thermal` is unavailable on EC2 VMs; the Temperature row always showed `—`. Replaced with process CPU utilisation read from `OperatingSystemMXBean.getCpuLoad()` (0.0–1.0, available on all JVM platforms, no sysfs). Changes:
- `NodeHealth` record: field `temperatureCelsius` removed, `cpuLoad` added (same sentinel -1.0 convention, clamped to 0.0 on first-sample unavailability).
- `HealthReporter.buildProbeJson()`: `readTemperatureCelsius()` + all sysfs helpers (`findThermalZone`, `findHwmonTemp`, thermalPath/thermalProbed state) removed; replaced by 5-line `readCpuLoad()`.
- `HealthMain.NodeHealthDto`: `temperatureCelsius` field → `cpuLoad`.
- Dashboard HTML (both `HealthMain` and `InferenceApiServer` embedded console): "Temperature" row → "CPU load" formatted as `XX.X %`.

**Fix 2 — Role-conditional secondary metric: coordinator shows Latency P99, nodes show Throughput.**
`Latency P99` was populated by `HealthReporter.recordLatency()`, which is only called from `InferenceApiServer` on the coordinator JVM. Worker nodes always showed `—`. Added a `nodeRole` field (`"coordinator"` | `"node"`) to `NodeHealth` and `NodeHealthDto` so the dashboard can branch:
- **Coordinator card** — Latency P99 (ms): end-to-end generation time, already wired via `InferenceApiServer.setLatencyReporter()`.
- **Worker node cards** — Throughput (MB/s): activation bytes forwarded per second via new `HealthReporter.recordBytes(long n)` + `drainThroughput()` (atomic byte counter drained each probe interval).

Wiring:
- `EmbeddedNodeServer`: retained `NodeServiceImpl` reference as `serviceImpl` field; added `setHealthReporter(HealthReporter)` on outer class delegating to a new package-private setter on the inner class. `forwardPass()` calls `hr.recordBytes(encodedOutput.length)` after each `responseObserver.onNext()`.
- `NodeMain`: constructs reporter with `nodeRole="node"`, calls `server.setHealthReporter(reporter)` after `server.start()`.
- `CoordinatorMain`: constructs reporter with `nodeRole="coordinator"`.
- `HealthReporter` constructors: 2-arg and 3-arg remain backward-compatible (default role `"node"`); new canonical 4-arg constructor `(nodeId, nodeRole, healthBaseUrl, intervalMs)`. Added `startForCoordinator(healthBase)` factory alongside existing `startForNode(nodeId, healthBase)`.
- `buildNodeDetail()` switched from `Map.of()` (10-entry limit) to `Map.ofEntries()` to accommodate 12 fields.

**Investigation 3 — Why 1 of 10 concurrent sessions produced no tokens (no code change).**
Root cause: gRPC `ServerBuilder.forPort(port)` with no custom executor defaults to a thread pool bounded by `~2 × CPU count` (4 threads on `m7i-flex.large`). With 9 sessions concurrently running prefill (26 steps × 9 = up to 234 in-flight blocking stubs), all 4 gRPC threads on each node were saturated. The 10th session's first `pipeline.forward()` call queued behind them for ~8.5 minutes until prefill of the other 9 finished. The fix is `ServerBuilder.forPort(port).executor(Executors.newVirtualThreadPerTaskExecutor())` — virtual threads don't block OS threads on gRPC I/O. JFR evidence: `juno.ForwardPass.decode.p95_ms = 3095 ms` on node-1 (coordinator node running layers 0–8 plus the REST server) vs 914 ms on node-2; coordinator log confirms 10 tokenizer encodes but only 9 near-simultaneous prefills.

All modules compile. All existing tests pass (NodeHealth, HealthEvaluator, HealthReactor constructors updated to 9-arg signature).

---

**Session 27** — GPU lifecycle, multi-device shared contexts, CUDA streams, Llama VRAM fallback, docs.

- **`ForwardPassHandler.releaseGpuResources()`** — default no-op; **`LlamaTransformerHandler`** and **`Phi3TransformerHandler`** close all **`DeviceHalfMatrix`** buffers. **`EmbeddedNodeServer`** invokes it on shard reload, load failure, and **`unloadShard`** (then swaps in **`StubForwardPassHandler`**).
- **`GpuContext.shared(int)`** — one process-wide **`GpuContext`** per CUDA device index (map + lock); **`close()`** remains a no-op for shared instances. **`ForwardPassHandlerLoader.selectBackend()`** and **`EmbeddedNodeServer`** honour **`-Djuno.cuda.device=N`**, validated against **`CudaAvailability.deviceCount()`**.
- **`CudaMatVec`** — per-thread **non-blocking CUDA stream**; **`cublasSetStream_v2`** + **`cudaMemcpyAsync`** for resident FP32/FP16 **`x`/`y`** transfers; **`synchronized(gpuContext.cublasSerializationLock())`** around stream binding and kernels. Host **`sgemv(float[],…)`** also runs under the same lock.
- **Llama GPU OOM** — upload wrapped like Phi-3: on **`cudaMalloc`** failure, partial **`DeviceHalfMatrix`** buffers are **`close()`**d and inference falls back to **CPU quantised** matmul for those projections.
- **Docs/tests:** **`README.md`**, **`docs/arch.md`**, **`GpuContextTest`** (multi-GPU assumption), **`NodeMain`** Javadoc for **`juno.cuda.device`**.

All modules build and all tests pass. Verified end-to-end with:
- TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf
- TinyLlama-1.1B-Chat-v1.0.Q5_K_M.llamafile
- TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf
- Meta-Llama-3.2-1B-Instruct-Q8_0.llamafile
- phi-3.5-mini-instruct.Q4_K_M.gguf on a 3-node CPU cluster
- Phi-3.5 GPU matmul path: `CudaMatVecBackendTest` FP16 resident matvec + `mvn test -Dgroups=gpu -pl node` on CUDA 12.x

**Session 26** — Phi-3 GPU matmul, FP16 resident weights, CLI and local GPU wiring.

`Phi3TransformerHandler` GPU path uploads dequantized fused QKV / FFN slices and output projection as **`DeviceHalfMatrix`** (IEEE FP16 on device, roughly half the VRAM of `DeviceFloatMatrix`). Forward uses **`CudaMatVec.sgemv(DeviceHalfMatrix, x)`**, implemented with **`cublasHSSgemvStridedBatched`** — same `(CUBLAS_OP_T, m=cols, n=rows, lda=cols)` layout contract as the proven **`cublasSgemv_v2`** path for row-major `A`. Host `float[]` activations are converted to FP16 for the per-call device `x` buffer; accumulation stays FP32. Earlier **`cublasSgemmEx` / `cublasGemmEx`** mixed-dtype attempts returned `NOT_SUPPORTED` / `INVALID_VALUE` on common stacks; the HSS strided-batched GEMV avoids that.

**Session 26** — Native LoRA merge (`juno merge`).

`LoraMerge` (new, `node` module) writes a new GGUF file from a base model and a `.lora` checkpoint without re-quantising the patched tensors. The 44 LoRA-adapted projection weights (wq/wv on every layer) are stored as F32; all other tensors are copied verbatim in their original quantised encoding. F32 is required because the LoRA delta (~6×10⁻⁴) is smaller than Q4_K quantisation noise (~3×10⁻³) — re-quantising would silently erase the training. Verified: merged TinyLlama recalls `/train-qa` facts (name "Dima") correctly under `./juno local` with no `.lora` sidecar.

`GgufReader` gains five new public methods needed by the GGUF writer: `ggufFileOffset()`, `metadataSectionEnd()`, `tensorOrder()`, `tensorNelems(name)`, and keeps the existing `tensorAbsoluteOffset` / `tensorType` / `tensorDims`. Internal storage changed from `HashMap` to `LinkedHashMap` so `tensorOrder()` is stable. A `List<String> tensorOrder` field is added to preserve insertion order.

`LoraMergeMain` (`juno-player` module) — CLI entry point for `juno merge`. Reads `--model-path`, `--lora-path`, `--output`, `--heap`. Derives `<model>.lora` and `<model>-merged.gguf` as defaults.

`run.sh` gains `cmd_merge()` and the `merge)` dispatch case.

`ConsoleMain` `/merge-hint` REPL command updated: now prints the actual `./juno merge` invocation instead of the old "contributions welcome" message.

Three bugs fixed during development of `LoraMerge`:
- **Q4_K**: `d = maxRange/63` → `d = maxRange/(63×15)`. Previous formula collapsed all 4-bit quant values to `{0,1}`.
- **Q5_K**: same bug, factor 31. `d = maxRange/63` → `d = maxRange/(63×31)`.
- **Q3_K scRaw packing**: aux0/aux1 high-nibble extraction used a broken two-pass utmp reconstruction; replaced with a clean direct inverse of `GgufReader.loadQ3_K`.

**Session 25** — Code quality: dead code removed, test helpers moved to test scope, docs fully updated.


`CyclicForwardPassHandler` moved from `node/src/main` to `node/src/test`. It is a deterministic stub with no business value without a model; it belongs exclusively in the test compilation unit. `EmbeddedNodeServer` no longer imports it — the three call sites (pre-load placeholder, model-load-failure fallback, no-model stub mode) are now served by a new private `StubForwardPassHandler` inner class that returns zero-filled arrays of the correct shape with no test machinery. `node/pom.xml` gains a `maven-jar-plugin` `test-jar` execution so other modules can still import `CyclicForwardPassHandler`; `coordinator/pom.xml` and `juno-master/pom.xml` declare the `node:tests` classifier dependency.

**VRAM / OOM:** GPU buffer allocation is wrapped; on failure (including `cudaMalloc` OOM), partial device buffers are closed and the handler falls back to **CPU quantised** `LlamaTransformerHandler.matVec`-style matmul for those projections.

**`ConsoleMain`:** missing **`break`** after **`--cpu`** fixed — parsing no longer fell through into **`--lora`**, which incorrectly set `loraMode` when forcing CPU inference.

**`ConsoleMain.runLocalRepl`:** one shared **`GpuContext`** + **`CudaMatVec`** instance for every in-process shard load (avoids redundant cuBLAS contexts and matches production “one GPU per JVM” usage).

**Tests:** `CudaMatVecBackendTest.device_half_matrix_sgemv_matches_host_path` (512×512) anchors FP16 resident correctness vs `LlamaTransformerHandler.matVec`.

**JFR:** `MatVecEvent.backend` **`cuda-resident-fp16`** labels the Phi FP16 device path. (As of session 27, Llama GPU resident weights also use **`cuda-resident-fp16`**; **`cuda-resident`** remains for **`DeviceFloatMatrix`** / tests.)

---

**Session 26** — LoRA inference overlay (`--lora-play`), Q&A training mode (`/train-qa`), diagnostic tracing, and AWS deploy hardening.

### `--lora-play PATH` — apply trained adapters at inference in any mode

Pre-trained `.lora` checkpoint files can now be applied read-only at inference time without entering the `lora` REPL. Three modes are supported:

**`local` mode:**
```bash
./juno local --model-path model.gguf --lora-play /path/to/model.lora
```
`ConsoleMain.runLocalRepl()` calls `LoraAdapterSet.load(Path.of(loraPlayPath))` before building the shard handlers and passes the result into `ForwardPassHandlerLoader.load(..., playAdapters)`.

**`cluster` mode (forked JVMs):**
```bash
./juno --model-path model.gguf --lora-play /path/to/model.lora
```
`ClusterHarness.withLoraPlay(path)` injects `-Djuno.lora.play.path=PATH` into every forked node JVM command. `EmbeddedNodeServer.NodeServiceImpl` reads this property at construction and loads adapters inside `loadShard()` before the `ForwardPassHandlerLoader` call.

**AWS deployed cluster:**
```bash
./launcher.sh juno-deploy.sh setup --lora-play /absolute/path/to/model.lora
```
See AWS section below.

### `ForwardPassHandlerLoader` — new LoRA overload

```java
// New canonical overload — all others delegate to this
public static ForwardPassHandler load(
    Path modelPath, ShardContext context, MatVec backend,
    LoraAdapterSet adapters) throws IOException
```

When `adapters != null`, the loader routes to `LoraTrainableHandler` (inference-only, no optimizer attached) instead of the architecture-specific handler. When `adapters == null` the existing `phi3` / `llama` dispatch is unchanged. `selectBackend()` promoted from package-private to `public` so juno-player-module callers can reuse it.

### `ClusterHarness` — `withLoraPlay()` fluent method

```java
harness.withLoraPlay("/path/to/model.lora");
```

Stores the path and injects `-Djuno.lora.play.path=PATH` into the `launchNode()` JVM command, after the JFR flags. Without this, forked node JVMs start with `loraPlayPath=null` and run the base model regardless of what the coordinator is told.

### `/train-qa` — conversational Q&A training

New REPL command in `lora` mode for training single-fact associations:

```
you > /train-qa What is my name? A: Dima
  Question: What is my name?
  Answer  : Dima

  Formatted as 4 Q&A pairs  ·  model type: tinyllama
  Training  rank=8 · lr=1.0E-4 · 40 steps ...
  - done  loss=▼ 1.53 (−0.83)
```

The command auto-generates 4 phrasings of the question (exact, `Can you tell me: ...`, `Please answer: ...`, plus one repeat) to improve generalization. The chat template appropriate for the model type (detected from the model path) is applied to each pair. Flags `--lora-steps-qa N` and `--lora-early-stop F` control training depth.

Separator syntax: `Q: <question> A: <answer>` or `<question> A: <answer>`.

### Diagnostic tracing (`--verbose`)

All tracing is prefixed `[TRACE]` for easy grep. Added to:

| Location | What is shown |
|----------|---------------|
| LoRA REPL startup | Model type (chat template key), model path, all LoRA hyperparameters |
| `/train-qa` | Exact formatted training text with `↵` for newlines, token count, token IDs (verbose only) |
| Per training step (verbose) | `step=N loss=F chunk=M/T ms=D` |
| Cluster inference (verbose) | Chat template key used for each inference request |
| `juno-deploy.sh` bootstrap | Per-node params baked into user-data script |
| `juno-deploy.sh` SCP | Local source, remote target, per-node `node.env` patch |
| `juno-deploy.sh` coordinator env | Full `cluster-nodes.env` contents echoed after write |

### AWS deploy hardening (`juno-deploy.sh`)

Multiple bugs fixed during end-to-end AWS validation:

**Double base64 encoding (cloud-init rejected user-data).** `--user-data` was passed as a pre-base64-encoded string. AWS CLI base64-encodes it again; cloud-init received double-encoded garbage and logged `Unhandled non-multipart (text/x-not-multipart) userdata`. Fix: write user-data to a temp file and pass `file:///tmp/juno-userdata-*.sh` — the CLI reads it raw and does single encoding. The `[TRACE]` size line now also prints `first-line: #!/bin/bash` so shebang presence is visible in the setup log.

**TRACE logs contaminating user-data.** `_build_node_userdata` is called as `USER_DATA=$(_build_node_userdata ...)` which captures all stdout. The four `log` / `[TRACE]` calls inside the function were writing to stdout, prepending ANSI escape codes before `#!/bin/bash`. Cloud-init saw no shebang on line 1 and skipped execution. Fix: all `log` calls inside `_build_node_userdata` now redirect to stderr with `>&2`.

**Relative `--lora-play` path not resolved.** When called from `scripts/aws/`, a path like `../models/model.lora` resolves to `scripts/models/model.lora` (which doesn't exist). `_scp_lora_to_nodes` hit the `[[ ! -f ]]` guard and returned silently, leaving `node.env` with empty `JUNO_LORA_PLAY_PATH`. Fix: `--lora-play` is resolved to absolute path at parse time via `realpath`. `setup()` also validates the file exists before any AWS spend.

**Race condition: coordinator started before node restart completed.** `_scp_lora_to_nodes` previously used `systemctl restart --no-block` and polled `systemctl is-active` to detect readiness. The old instance remained `active` during shutdown so the poll returned immediately, `_write_cluster_env_and_start_coordinator` ran, and the coordinator sent `loadShard` to the old (no-LoRA) instance. The restarted instance came up 19 minutes later, too late. Fix: synchronous stop → patch → start per node: `systemctl stop juno-node` (synchronous, waits for JVM exit), `sed` patch of `node.env`, `systemctl start juno-node` (synchronous, returns once gRPC port is bound, ~2s). Coordinator only starts after all three nodes have confirmed `active` status with correct env.

**Local relative path baked verbatim into `cluster-nodes.env`.** Even when SCP succeeded, the coordinator received `JUNO_LORA_PLAY_PATH=../models/...` (the pre-`realpath` value), causing `model load failed: ../models/...` on the nodes. Fix: `_scp_lora_to_nodes` updates the global `LORA_PLAY_PATH` to the remote absolute path (`/opt/juno/models/<basename>`) before returning, so `_write_cluster_env_and_start_coordinator` writes the correct value.

**`_write_cluster_env_and_start_coordinator` missing closing brace.** The `}` was accidentally elided, causing `scan_regions()` to be parsed as part of the function body.

**End-to-end verification:**
```
you> what is my name?
bot> Dima
```
Confirmed working on 3 × m7i-flex.large AWS cluster (eu-north-1) with TinyLlama-1.1B-Chat-v1.0.Q4_K_M and a `.lora` adapter trained locally, SCPed and deployed via `juno-deploy.sh setup --lora-play`.

---

**Session 34** — Windows launcher fixed: `run.bat`/`juno.bat` fully functional; docs updated with Windows examples. *(this session)*

**Session 33** — Model support documentation: Phi-3 supported; Gemma, Qwen 2 / Qwen3 / Qwen3.5 under development. *(unchanged)*

**Session 24** — Configurable activation byte order (`--byteOrder BE|LE`). *(unchanged)*

**Session 22** — Q2_K and Q3_K quantization support. *(unchanged)*

**Session 21** — Two new deployment fat-jar modules and a unified AWS script. *(unchanged)*

**Session 20** — GPU inference actually wired end-to-end. *(unchanged)*

**Session 19** — metrics module, Meta-Llama 3 tokenizer fix, AWS infrastructure scripts. *(unchanged)*

**Session 18** — GPT-2 BPE tokenizer, JFR instrumentation fixes. *(unchanged)*

**Session 17** — AWS infrastructure scripts. *(unchanged)*

**Session 14** — LoRA fine-tuning + JFR profiling. *(unchanged)*

---

## Status

**Session 23** — JFR auto-extraction for local and cluster modes; AWS deploy gains `--jfr` with remote JFR collection. *(unchanged)*

**Session 16** — Naming cleanup: the Session-12 GPU/hardware rename applied consistently across remaining files, tests, and Javadoc. *(unchanged)*

**Session 13** — Tensor parallelism added as a second parallelism mode (`--ptype tensor`, alongside pipeline). Star/coordinator-centric AllReduce. Follow-up fixes: `ClusterHarness.startTensorParallel()` no longer hardcodes TinyLlama constants; fixed an eager `float[]` OOM in tensor-parallel mode; added tensor-parallel checks 7–8 to `ModelLiveRunner`.

**Session 12** — Renamed the GPU/hardware-facing classes for clarity ahead of the ROCm work (`GpuMatVec` → `MatVec`, etc.); removed the now-redundant `GpuForwardPassHandler`; kept `ForwardPassHandler` and `TransformerHandler` as separate interfaces by design (routing vs. math).

**Session 11** — Phi-3 family support: `Phi3TransformerHandler` (Phi-3's attention/FFN shape differs from LLaMA's), `ForwardPassHandlerLoader` routes by GGUF architecture metadata, lazy dequantization via `GgufReader.QuantizedTensor`/`tensorRaw()`, a vocab-size fix in `LlamaConfig`, and a chat-template routing fix so `ChatTemplate.forModelType()` resolves by exact match before falling back to substring match.

**Session 10** — GPU acceleration layer: `MatVec` interface abstracts the matmul backend, with `CpuMatVec` (existing parallel path) and `CudaMatVec` (cuBLAS via `org.bytedeco`) implementations; `DeviceFloatMatrix` uploads weights to VRAM once; `GpuContext` owns the cuBLAS handle lifecycle; `CudaAvailability` does safe, cached CUDA runtime detection so CPU-only machines don't crash on class load. GPU tests gated behind a `-Pgpu` Maven profile and `@Tag("gpu")` to keep default CI GPU-free.

**Session 9** — Multi-turn session KV cache reuse. Previously every REPL turn re-prefilled the entire conversation from scratch (latency grew turn over turn: 23s → 75s on TinyLlama). Added a stable `sessionId`-keyed cache path (`InferenceRequest.ofSession()`, `GenerationLoop.kvCacheKey()`) so only new tokens are prefilled. Turn latency is now flat (~7-8s) regardless of conversation length.

**Session 8** — Cross-platform launcher: unified `juno` / `juno.bat` entry points delegating to `scripts/run.sh` / `scripts/run.bat`, with `console`, `cluster`, and `live` subcommands and shared JVM flags (`--enable-preview`, `--enable-native-access`, ZGC/G1 tuning). Added `logback.xml` to `juno-player` and `integration` to silence default DEBUG-level gRPC/Netty logging. Fixed all 6 `ModelLiveRunner` checks (greeting-vocabulary coverage, raw SentencePiece marker leakage, determinism assertions).

**Session 7** — Fixed broken multi-turn REPL output. Root cause: `GenerationLoop` evicted KV cache after every turn while still hitting the prefix cache, serving stale/freed KV. Interim fix: disable prefix cache for the single-request path and always re-prefill (correct but O(N), later superseded by Session 9's proper fix). Also fixed chat-template selection for TinyLlama via `ChatModelType.fromPath()`.

**Session 6** — Performance and correctness: parallelized `matVec()` in `LlamaTransformerHandler`, parallelized shard loading across nodes, suppressed the EOS token's decoded piece from streamed output, and switched the default activation dtype to FLOAT16 with JVM tuning flags in `scripts/run.sh`.

**Session 5** — Three correctness bugs found during real-model verification with TinyLlama, all fixed: (1) missing `"tinyllama"` chat-template registration caused ChatML tokens to be sent to a Zephyr-trained model, producing garbage output; (2) `decodeToken()` leaked the raw SentencePiece `▁` space-marker character into streamed output (batch `decode()` was already correct); (3) `Q6_K` dequantization used a flat loop that indexed the wrong `qh` byte for block positions ≥32, corrupting the majority of every Q6_K-quantized weight tensor. Added a golden-value regression test (`GgufReaderTest`) built against synthetic in-memory GGUF files.

**Session 4** — Real model inference wired end-to-end for the first time: `GgufReader` (pure-Java GGUF v2/v3 parser, no JNI, dequantizes Q4_0/Q4_K/Q6_K/Q8_0/etc.), `LlamaConfig` (hyperparameters from GGUF metadata), `LlamaTransformerHandler` (LLaMA-family forward pass: RMSNorm, RoPE, GQA attention, SwiGLU FFN, residual connections), and `GgufTokenizer` (SentencePiece BPE reading its vocabulary straight from GGUF metadata, no external `tokenizer.model` file). Also split prefill and decode into two explicit phases in `GenerationLoop`, matching standard LLM inference practice.

---

## 13. Build Status (snapshot, session 15)

All modules built SUCCESS on JDK 25: `api`, `registry` (11 classes), `tokenizer` (9), `sampler` (9), `kvcache` (8), `health` (6), `node` (26, largest module — transformer handlers, GGUF codec, GPU matmul backends, LoRA), `coordinator` (14), `juno-player` (6 main classes), and the `integration` test module (`ModelLiveRunner`, `InProcessClusterIT`, `ThreeNodeClusterIT`, `TensorParallelClusterIT`, `GpuForwardPassIT`). Roughly 475 `@Test` methods total, 0 failures, 0 errors.

## 12. Technology Summary

Java 25, multi-module Maven build. GPU compute via `org.bytedeco` CUDA bindings (cudart + cuBLAS); distributed state and leader election via Hazelcast (`CP FencedLock`); node-to-node data plane over gRPC/Protobuf; RDMA networking via jVerbs; concurrency via Java 25 virtual threads and `CompletableFuture`; REST API served by Javalin (deliberately not Spring Boot), spec generated from OpenAPI 3.0; KV cache has two levels (GPU VRAM, then Caffeine on JVM heap, no disk level); circuit breaking via Resilience4j; metrics via Micrometer/Prometheus behind the JDK's built-in `HttpServer`; tokenizer via DJL SentencePiece JNI (with a pure-Java `GgufTokenizer` fallback); weights in GGUF format; sampler is pure Java with zero external dependencies.

## 11. Full Configuration Reference

Original YAML configuration skeleton covering `cluster` (seed nodes, backup count), `coordinator` (ports, queue depth, batch size, preemption strategy), `scheduler` (max wait, priority weights), `node` (gRPC port, VRAM headroom), `kv-cache` (GPU/CPU cache capacity and eviction policy — no disk level), `health` (probe interval, VRAM warning/critical thresholds, circuit breaker parameters), and `sampling` (default and named profiles: `deterministic`, `creative`). Current authoritative flag/config reference lives in the CLI Reference part of `juno-documentation`.

## 10. Full Token Generation Data Flow

End-to-end trace of a single request: tokenizer encodes the chat-templated prompt; the prefix cache is checked for a reusable KV prefix; the pipeline prefills all prompt positions except the last; the decode loop then calls `pipeline.forward()` once per step, samples the next token, streams it to the client (SSE/gRPC), and repeats until EOS or `maxTokens`; on completion the future resolves and (for sessions) the prefix is cached rather than evicted.

## 9. Activation Compression and Integration Test Infrastructure

**Activation compression:** pipeline-parallel node hops ship full activation tensors over the network; at 70B scale (hidden_dim 8192, seq_len 4096) that's 64MB per hop in FLOAT32. Added an `ActivationDtype` field (FLOAT32/FLOAT16/INT8) negotiated per request so hops can trade precision for bandwidth (FLOAT16 halves the payload, INT8 quarters it), and so heterogeneous nodes (different VRAM budgets) can each request the precision they can afford — this is the quantization-aware sharding mechanism, complementing the GGUF file's own per-layer weight quantization. Implemented in `node/ActivationDtype.java` and `node/ActivationCodec.java` (manual IEEE-754 half-float bit manipulation, no JNI).

**Integration test infrastructure:** `InProcessClusterIT` (zero network, in-JVM stub pipeline, ~250ms) and `ThreeNodeClusterIT` (forks 3 real `NodeMain` JVMs, real gRPC, ~16GB memory budget) exercise the cluster end to end. `ModelLiveRunnerIT` runs 6 real-model checks (greeting response, no raw SentencePiece markers, question answering, greedy determinism, multi-turn conversation, FLOAT16 parity) against an actual GGUF file, disabled by default and activated with `-Pintegration`. `LoadShardsParallelTest` is the timing regression anchor proving shard loading happens in parallel, not serially.

## 8. Actors — Design Decisions

*Status note: this section records the original design, not the current code. The Hazelcast-backed pieces it describes (the distributed `IMap` model registry, the weighted seed-node election, and leader/standby coordinator election with `CP FencedLock`) were never implemented: no source file uses a Hazelcast API, the `RegistryService` RPCs in `inference.proto` had no implementation, and the Hazelcast dependency was declared but unused (the RPCs and the dependency have since been removed). `FaultTolerantPipeline` exists and is unit-tested, but the production cluster launch path does not construct it, so a lost node currently fails the request instead of failing over. The sampler order quoted below is also out of date; the current order is presence penalty, repetition penalty, temperature, top-k, softmax, top-p, sample (see `Sampler`).*

Model registry and shard planning live in a Hazelcast distributed `IMap` (no single point of failure); seed-node election uses an IMQ-inspired weighted score (connectivity, stability, betweenness centrality, VRAM); sharding is greedy and VRAM-aware but capped per node so a single large-VRAM node can't starve later nodes of layers (`ShardPlanner`'s fairness cap). The coordinator uses static micro-batching (configurable window/size, default 8 requests / 50ms), a `PriorityBlockingQueue` (HIGH/NORMAL/LOW), and Java virtual threads throughout; `FaultTolerantPipeline` wraps each node in its own circuit breaker with a configurable retry policy (`none`/`once`/`aggressive`) and reports `CIRCUIT_OPEN` or `RETRIES_EXHAUSTED` as HTTP 503 with a `Retry-After` hint. The tokenizer supports LLaMA/TinyLlama/Mistral/Gemma chat templates by model-id lookup, defaulting to ChatML. The sampler is a pure-Java pipeline: temperature → top-k → top-p → softmax → repetition penalty → sample.

## 7. REST / HTTP — Revised Design

Deliberately not Spring Boot — too heavy for the target footprint. REST is served by Javalin (built on Jetty, ~1MB, explicit routing, no annotation magic, a good fit for virtual threads); the metrics endpoint uses the JDK's built-in `HttpServer` plus Micrometer, avoiding any extra framework dependency for a single `/metrics` scrape endpoint.

## 6. KV Cache — Revised Design

The original three-level design (GPU + off-heap + disk) was simplified to two levels, RAM only, no disk IO ever: GPU VRAM (hot, active sequences) and JVM heap via Caffeine (warm sequences, W-TinyLFU eviction). The off-heap and disk-backed candidates (OHC, Ehcache 3, Chronicle Map) were all dropped for the same reason: dead or JAXB-transitive-dependency-poisoned Maven artifacts that don't build cleanly on JDK 25. The prefix cache (a trie, checked before every forward pass) is unchanged — its purpose is to let concurrent clients sharing a system prompt pay for that prefix's compute once.

## 5. System Architecture

Clients reach the cluster via REST (Javalin) or streaming gRPC, behind a load balancer, to one of two coordinators (leader/standby, Hazelcast `CP FencedLock` for leader election). The leader owns tokenization, request scheduling, the autoregressive generation loop, sampling, and the prefix cache, and drives an `InferencePipeline` that fans out over the node cluster: gRPC carries the data plane (activations), Hazelcast carries the control plane (commands, state, health events). Each GPU node owns a contiguous slice of transformer layers; the first node also owns the embedding table, the last node owns the output projection.

## 4. API Module — What Was Built

Client-facing REST surface (`POST /v1/inference`, `/v1/inference/stream` for SSE, model load/list/status/unload, cluster health/nodes/shardmap) generated from an OpenAPI 3.0 spec via `openapi-generator-maven-plugin` (jaxrs-spec mode). Internal node-to-node communication is a separate gRPC surface (`inference.proto`, never exposed to clients) with three services: `InferenceService` (client-facing), `NodeService` (coordinator-to-node forward pass/shard load/unload), and `RegistryService` (internal shard-map queries).

## 3. Maven Project Structure

Multi-module Maven build, JDK 25 throughout, group `cab.ml.juno`, artifact `juno`. Shared libraries: `api` (OpenAPI + gRPC + proto codegen), `registry`, `tokenizer`, `sampler`, `kvcache`, `health`, `lora`. Core engine: `node` (GGUF parsing, quantization codecs, CPU/CUDA/ROCm matmul backends, transformer handlers). Orchestration: `coordinator` (scheduling, generation loop, REST) and `juno-player` (the REPL and cluster harness). Executables: `juno-master` (`CoordinatorMain`) and `juno-node` (`NodeMain`). Key dependency versions locked early and unchanged since: Hazelcast 5.4.0, gRPC 1.63.0, Protobuf 3.25.3, `org.bytedeco` CUDA 12.6-9.5-1.5.11, DJL 0.27.0, Caffeine 3.1.8 (the only cache library — see §6), Resilience4j 2.2.0, Micrometer 1.13.0, Javalin 6.3.0 (explicitly not Spring Boot), JUnit 5.10.2. Spring Boot, OHC, Ehcache, and Chronicle Map were all evaluated and removed early for transitive dependency failures (dead repos, JAXB dependency chains).

## 2. Hardware Stack

Reference cluster: 16 commodity PCs, each with a 4GB-VRAM GPU (64GB total VRAM across the cluster), an 8+ core CPU, 16-32GB RAM for the KV cache JVM heap, and NVMe storage for fast shard loading. Networking: 10GbE to start (25GbE ideal), a managed switch with jumbo frames, RDMA (GPU-to-wire, bypassing the CPU). Total extra networking cost for 16 machines: roughly $800-1000 — far cheaper than a single 64GB GPU.

## 1. Vision

A fully Java-native distributed LLM inference engine that runs large language models across a cluster of commodity GPUs, replacing the need for a single expensive high-VRAM card with a network of affordable machines. Core philosophy: no Python, no GIL, real threads; no Spring Boot, no framework bloat; commodity hardware over premium hardware; Java distributed tooling (Hazelcast, gRPC) over NCCL/MPI; pipeline parallelism (LAN-friendly, no InfiniBand required); open source, Java ecosystem first.

```
  juno — Distributed Java LLM Inference Engine
  Full Architecture Design Document
  JDK 25 · Maven · Java-native · Commodity GPU Cluster
```
