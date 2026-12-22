(ch-5-7)=
# 5.7. Retrieval

The `retrieval` module finds the passages that answer a question, inside the application's own JVM, with no external
service: keyword search and vector search over one set of passages, fused by rank, optionally reordered by a reranker.
It builds on the embedding models ([Chapter 5.5](#ch-5-5)) and rerankers ([Chapter 5.6](#ch-5-6)) of the in-process
facade ([Chapter 1.3](#ch-1-3)).

```xml
<dependency>
  <groupId>cab.ml</groupId>
  <artifactId>retrieval</artifactId>
  <!-- version comes from juno-bom -->
</dependency>
```

## A first search

```java
ModelStore store = ModelStore.open();
SupportedModel model = store.catalog().byId("nomic-embed-text-v1.5");
try (JunoPlayer player = JunoPlayer.builder(store.ensure(model, System.out)).build()) {
    Retriever retriever = Retriever.builder(PlayerEmbedder.of(model, player)).build();
    for (Passage p : Chunker.chunks("handbook.md", Files.readString(Path.of("handbook.md"))))
        retriever.add(p);
    List<Hit> hits = retriever.search("What does ERR_4021 mean?");
}
```

`PlayerEmbedder.of` takes the model's query and document prefixes from its store entry: Juno adds none itself
([Chapter 13.9](#ch-13-9)), and many retrieval models are trained with them. `embedQuery` and `embedDocument` add them;
`embedRaw` embeds the text as given, for symmetric comparisons such as routing or caching.

## Modes

| Mode | Rankings | Use |
|---|---|---|
| `VECTOR` | Vector search | Meaning: paraphrases, questions worded unlike the text |
| `KEYWORD` | BM25 over words and identifiers | Exact strings only |
| `HYBRID` | Both, fused by reciprocal rank | Every query pays for both |
| `AUTO` (default) | `HYBRID` when the query holds an identifier, else `VECTOR` | Prose and identifiers alike |

An identifier is a word whose exact form matters more than its meaning: one that starts with `--`, holds `_` or `/`,
is camelCase, mixes letters and digits, or holds digits with an inner `-` or `.` (`--max-choices`, `x_juno_session_id`,
`/v1/rerank`, `JunoPlayer`, `ORA-00942`). `QueryShape.hasIdentifier` decides. A hyphenated name without digits, such
as `nomic-embed-text`, counts as prose.

Keyword search keeps each identifier whole beside its parts: `ERR_4021` is indexed as `err`, `4021` and `err_4021`, so
the exact code is one rare word while its pieces still match prose. Embedding models read such strings as noise;
measured on this documentation with two question sets, one of plain prose and one of identifiers, keyword search
helped the identifier questions with both store embedding models and did not help the prose questions. `AUTO` gives
exactly the vector result on prose and adds keywords where they help.

`RetrieverOptions` sets the mode, the candidates each ranking contributes (default 20), the hits returned (5) and the
fusion constant (60).

## Reranking

`Retriever.builder(...).reranker(PlayerReranker.of(rerankerPlayer))` reorders the candidates with a reranker and fuses
its order with the mode's. A reranker reads the query and each passage together, which is more precise and slower;
whether it helps depends on the embedding model and the questions, so measure it on your own.

## Adding and deleting

`add` embeds a passage and indexes it both ways. `delete(id)` removes it from both; an update is a delete, then an
add. A deleted passage never appears in a later result. `Bm25Index` filters deleted passages at once and drops them
from its statistics on `compact()`.

## Input limits

An embedding model reads a limited number of tokens, and a reranker counts the query and the passage together. Juno
refuses an input over the limit instead of cutting it; `Retriever.add` and `PlayerReranker` say which passage was
refused. `Chunker.chunks(file, text, maxWords)` splits documents into passages: Markdown by `##` section (the text
before the first section under the file's `#` title), anything else by paragraph, each part at most `maxWords` words
(default 200). Words are not tokens: text dense with flags, tables and code can take three tokens a word, so pick the
limit for the model, and lower it if a passage is refused.

## Indexes

`KeywordIndex` and `VectorIndex` are interfaces; `Indexes` is the one place the implementations are chosen, in memory:
`Bm25Index` and `ExactVectorIndex`, which compares the query with every vector. A vector index belongs to one embedding
model and refuses a query of another. Another implementation proves itself with the contract tests shipped as
`cab.ml:retrieval:tests` (`KeywordIndexContract`, `VectorIndexContract`).

## Measure on your own data

Which mode, and whether a reranker helps, depends on the corpus, the questions and the embedding model. The
`cab.ml.juno.retrieval.eval` package answers that on your own data. Write questions with known answers, one per line
with three tab-separated fields: the question, the files that answer it (separated by `|`), and a phrase of the
answering passage:

```text
What does ERR_4021 mean?	errors.md	ERR_4021 means
How do I get my money back?	billing.md|faq.md	refund within 30 days
```

Then score the modes and write the report:

```java
List<Passage> passages = Fitting.fit(corpus, embedder::embedDocument).passages();
Report report = Evaluation.builder(embedder, passages)
        .set("support", QuestionSets.readTsv(Path.of("questions.tsv")))
        .arm(Mode.VECTOR, false).arm(Mode.HYBRID, false).arm(Mode.AUTO, false)
        .build().run();
HtmlReport.write(report, Path.of("retrieval-report.html"));
```

From the console, with no code:

```bash
./juno ret-eval --docs docs/ --questions questions.tsv --model nomic-embed-text-v1.5 --reranker bge-reranker-base
```

`ret-eval --help` lists every flag; `--validate` checks the questions without loading a model; the report goes to
`ret-eval/` (`--out` moves it). The answering files in the question sets are paths under `--docs`.

`validate()` lists the questions no passage answers, before anything is embedded. `Fitting.fit` halves the passages a
model refuses until they fit; run it with the strictest model of a comparison, so every model sees the same passages.
Each arm searches through a `Retriever` over the same indexes, so the figures are the ones the application will get.
The report gives top-1, top-5 and mean reciprocal rank per question set and arm, and the rank of every question.
`toText()` and `toTsv()` give the same as text; the HTML file is self-contained, with no script and no external
resource, so it can be passed on as it is.

Freeze the questions before the first run, and keep a second set for any change you tune on the first: a setting
chosen on a question set and scored on the same set says little about the next question.

## See also

- [Chapter 5.5 -- Embeddings API](#ch-5-5)
- [Chapter 5.6 -- Rerank API](#ch-5-6)
- [Chapter 14.6 -- Private RAG](#ch-14-6)

---

[<- 5.6 Rerank API](#ch-5-6) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [6.1 On-Prem Cluster ->](#ch-6-1)
