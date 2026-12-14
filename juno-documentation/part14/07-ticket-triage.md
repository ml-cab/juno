(ch-14-7)=
# 14.7. Ticket Triage

Module `ticket-triage` of the cookbook ([Chapter 14.1](#ch-14-1)). Sorts support tickets into queues inside one
JVM, with no external service: two models from Juno's model store ([Chapter 3.11](#ch-3-11)) run side by side as
two `JunoPlayer`s, and each gives its own opinion on every ticket.

| Role | Default | What it does |
|---|---|---|
| Embedding model | `all-minilm-l6-v2` | Routes a ticket to the queue whose labelled examples are nearest; finds near-duplicates and topics in a batch ([Chapter 5.5](#ch-5-5)) |
| Chat model | the model given | Votes on the queue: its answer held to the queue names by a logit bias, several seeded choices per ticket ([Chapter 5.2](#ch-5-2)) |

## How a ticket is decided

1. **Nearest examples.** `learn` embeds each queue's labelled tickets; each queue becomes the normalized mean of
   its examples' unit vectors. A ticket goes to the queue with the highest cosine, with no generation. The
   router keeps the id of the embedding model its centroids came from and refuses a vector of any other model.
2. **The vote.** The prompt lists the queues, one line each. Every queue name must be a single token of the chat
   model's vocabulary: those tokens get a logit bias of +100 and the answer is one token long, so every answer is
   a queue name. A bias holds only the first token of an answer, so a name of several tokens is refused when the
   classifier is built (it would need a grammar instead, [Chapter 13.5](#ch-13-5)). Five choices run in one
   request (`JunoPlayer.choices` with a seed `s`); choice `i` equals a single request with seed `s + i`, so a
   vote is reproducible.
3. **The decision.** The ticket goes to the queue both opinions name when at least 3 of the 5 votes agree.
   Fewer agreeing votes, or a vote for another queue than the nearest examples, sends it to `human`, with the
   reason.

```java
try (TicketTriage triage = TicketTriage.open("all-minilm-l6-v2", chatModel, TicketTriage.SUPPORT_QUEUES)) {
    triage.learn(labelledTickets);                       // queue -> example tickets
    TicketTriage.Decision d = triage.triage(ticket, 7);  // queue or "human", the route, the vote, the reason
    LoraDatasetReport batch = triage.batch(tickets);     // near-duplicates and topics
}
```

## Duplicates and topics

`batch` embeds a list of tickets and reads it with Juno's `LoraDatasetReport`, the report `./juno lora` writes
for a training set ([Chapter 4.3](#ch-4-3)): near-duplicate pairs at cosine 0.95 or more, and topics as k-means
clusters, as many as there are queues, each listed with the ticket nearest its centre. A threshold grouping
chains short, varied tickets into one large topic; the number of queues is the better guess.

## The same over REST

One vote is one chat completion with `n`, `seed`, `max_tokens: 1` and a `logit_bias` on the queue names' token
ids ([Chapter 5.2](#ch-5-2)); the module README shows the request for TinyLlama's vocabulary.

## Choosing the models

Routing by nearest examples costs one small encoder pass per ticket; the vote costs a prompt pass on the chat
model for each choice, so it is the expensive opinion: route every ticket, and vote where a second opinion is
worth it. The default 1.1B chat model is often sure of a wrong queue (its choices agree), so with it the
cross-check against the nearest examples, not the agreement count, is what sends its mistakes to a person; a
larger chat model votes better. The module README shows a run with timings.

## Tests

`mvn clean verify -pl ticket-triage`: the router, the vote tally and the decision rule as unit tests; on the
store models, routing of 40 held-out tickets (at least 38 right), the planted duplicates found and nothing else,
one topic per queue, every vote answer a queue name, the decision rule on every held-out ticket, a vote equal
choice by choice to single seeded requests, and a queue name of several tokens refused.
