# LLM as a judge: ranking chunks

Code: `src/llm_judge/` (`judges.js`, `compare.js`). Ran it. Needs the index from the previous lesson
(`node src/more_chunks/build_index.js`).

## The idea

Cosine similarity compares small embedding vectors. It is fast but shallow: it can miss second-order
relationships. An LLM understands much more. So: retrieve many chunks by similarity (say 10),
let an LLM judge which are really useful, and pass only the best few (say 3) to the answer model.
This is a **node post-processor**, a step between the retriever and the response synthesizer:

```
question -> retriever (top-10 by cosine) -> post-processor (LLM judge -> top-3) -> synthesizer -> answer
```

Criteria an LLM can judge: relevance to the query, importance, sentiment, novelty/redundancy.
Risks: the judge has biases (favours jargon or topics it saw most), costs money, adds latency.

## Two approaches in the course

1. **RankGPT** (built-in, Python): the LLM sees all chunks at once and returns a ranking.
   LlamaIndex.TS has no `RankGPTRerank`, so `RankJudge` is our own version of the idea
   (listwise: one call, ranking of all chunks).
2. **Custom post-processor** (`ScoreJudge`): the LLM returns a 0 to 1 score per chunk
   (pointwise), we sort and keep the top 3.

In Node a post-processor is just an object with `postprocessNodes(nodes, query)`. Pass it as
`index.asQueryEngine({ similarityTopK: 10, nodePostprocessors: [judge] })`.

Our improvements over the course's custom version:
- Schema-enforced output with zod (`responses.parse`), instead of fragile text parsing.
- Fallback for bad output: ids the model forgot keep their place; chunks it did not score go last.
- Chunk text capped at 1,500 characters in the judge prompt to save tokens.

Two parameters people confuse: `similarityTopK` = how many chunks the retriever fetches;
`topN` = how many the judge keeps.

## Our results (one question, two runs)

Question: "Compare RAG and PEFT" (two topics). Index: 5,203 chunks of 512.

| Pipeline | Chunks that reached the LLM (similarity rank) |
|---|---|
| baseline top-3 | 1, 2, 3 |
| top-10 then RankJudge to 3 | 3, 4, 8 (all RAG chunks) |
| top-10 then ScoreJudge to 3 | 2, 3, 4 |

What I take from it:
- **RankJudge's chunk choice is reproducible**: in two runs, on two different builds of the index, it
  kept RAG-only chunks and dropped the PEFT ones that plain similarity had ("most relevant" favoured one topic).
  On multi-topic questions, ask the judge for coverage/diversity, not only relevance.
- **Its effect on the answer is not reproducible.** In the first run the answer said PEFT was "not described in
  the excerpt". When I re-checked, the answer covered PEFT well (the model filled in from its own knowledge,
  15 mentions, no disclaimer). One run proves little; do not conclude from a single answer.
- **ScoreJudge scores are coarse.** 4 to 5 of 10 chunks got 0.9, so ties decided the cut. Needs a finer rubric,
  or listwise ranking.
- Latency was 9 to 16 s per query. We did not time the judge call separately; the tuning harness measured it
  (about 0.5 s extra per question, see `docs/measuring-rag-knobs.md`).
- For a real verdict use many questions and metrics, which is what `src/rag_tuning/` does.

## When to use it

Worth it for specialised, hard questions where wrong context is costly, and when you retrieve a large
pool (the course suggests 100 chunks down to 20). Not worth it for general-knowledge chatbots where
cost and latency matter more. Always test in your own pipeline.

Not production-ready as written: no logging/metrics, no retries, no domain rubric.

## Takeaways

1. Embeddings retrieve cheaply; an LLM judge re-orders more intelligently, at a cost.
2. Retrieve wide (`similarityTopK`), then narrow (`topN`) with the judge.
3. Post-processors plug in between retriever and synthesizer.
4. Use schema-enforced output and handle malformed answers.
5. Pick the judging criterion carefully (relevance vs coverage). A judge can change the context in unwanted ways.
6. Measure before adopting.
