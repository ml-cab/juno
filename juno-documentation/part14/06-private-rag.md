(ch-14-6)=
# 14.6. Private RAG

Module `private-rag` of the cookbook ([Chapter 14.1](#ch-14-1)). Answers questions over a folder of Markdown
or text files inside one JVM, with no external service: three models from Juno's model store
([Chapter 3.11](#ch-3-11)) run side by side as three `JunoPlayer`s.

| Role | Default | What it does |
|---|---|---|
| Embedding model | `all-minilm-l6-v2` | Embeds every passage at ingest and the question at query time ([Chapter 5.5](#ch-5-5)) |
| Reranker | `bge-reranker-base` | Reads the question with each retrieved passage and scores the pair ([Chapter 5.6](#ch-5-6)) |
| Chat model | the model given | Picks the passages that answer (JSON citations) and answers from them |

## How a question is answered

Retrieval is the `retrieval` module's `Retriever` ([Chapter 5.7](#ch-5-7)).

1. **Ingest.** Every `.md` and `.txt` file under the folder is split into passages by `Chunker`: one per `##`
   section of a Markdown file (id `file#section-slug`, the heading kept in the text; the text before the first
   section under the file's `#` title), one per paragraph otherwise (id `file#n`); a passage over 200 words is
   split into parts. Each passage is embedded with the store entry's document prefix and indexed by keyword too;
   the vectors stay in memory with the id of the model that made them, and a query vector of another model is
   refused.
2. **Retrieve.** The question, with the store entry's query prefix, is embedded; the 20 nearest passages by
   cosine are kept. When the question holds an identifier (a code such as `VPN-809`, a flag, a name), keyword
   search runs too and the two orders are fused: the automatic mode.
3. **Rerank and fuse.** The reranker scores every retrieved passage against the question. The retrieval order
   and the reranker order are combined by reciprocal rank fusion (score = sum of `1 / (60 + rank)`), and the
   best 5 are kept. When no passage looks relevant to the reranker, its scores bunch together near its floor and
   their order says nothing; the fusion keeps what the embedding model found.
4. **Answer.** The chat model works in two short greedy calls over the 5 passages, each prefixed with its id.
   First the citations, under a grammar: `{"citations": [...]}` with one to three of the 5 ids, so it can cite
   nothing else. Then the answer, one sentence of free text from the cited passages only; generation stops if
   the model starts a question of its own. (A grammar over the answer text itself would make every token
   expensive to constrain.)

```java
try (PrivateRag rag = PrivateRag.open("all-minilm-l6-v2", "bge-reranker-base", chatModel)) {
    rag.ingest(Path.of("handbook"));
    PrivateRag.Answer a = rag.answer("Where can I leave my bicycle?");
    a.text();        // "Bike parking is in the basement, reached by the ramp on the north side."
    a.citations();   // [office.md#parking-and-bikes, ...]
}
```

`PrivateRagMain <folder> <chat-model.gguf> "<question>"` prints the answer, its citations, the passages with
their fused scores, and the Java heap in use with the three models loaded; the module README shows a run.

## Choosing the models

Any embedding model and any reranker of Juno's list can be named in `PrivateRag.open`. On the module's test
handbook (14 questions worded without the handbook's own phrases), `bge-reranker-v2-m3` puts the answering
section first more often than `bge-reranker-base`, and takes about three and a half times as long to rerank;
the base model with fusion meets the module's bar. The chat model follows the passages more closely the larger
it is; the tests use the store's default model with greedy decoding.

## Tests

`mvn clean verify -pl private-rag`: fusion and the answer grammar as unit tests (chunking, the indexes and the
model check are tested in `retrieval`); on the store models, retrieval (the answering section in the top 5 for all
14 questions and first for at least 12; over the handbook plus an IT page, for three questions that hinge on a code, in the top 5 for all and first for
at least 2) and answers (citations only among the passages given, the expected figure in the answer for three
questions). With the three models loaded the module's demo uses 1.8 GiB of Java heap; the README shows a run.
