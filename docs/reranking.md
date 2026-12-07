# Reranking

## The problem in plain words

The retriever (embeddings, BM25 or both) is fast, so it can scan thousands of chunks. But it is a rough judge:
the best chunk is often at position 7, not position 1, and a confusing chunk can sit in the top 5. If you feed
the LLM only the top 2 you may miss the answer; if you feed 10 you pay for noise and risk confusing the model.

**Reranking** = two stages. Stage 1 (cheap, rough): retrieve many candidates (say 10-100). Stage 2 (slower,
precise): a stronger model reads the question together with each candidate and sorts them. Keep only the best few.

## Overview

1. Retrieve N candidates (N bigger than you need).
2. A reranker scores each candidate against the question and sorts best to worst.
3. Keep the top few and give only those to the LLM.

Why is the reranker better than the embedding search? An embedding is computed for the chunk and the question
*separately* and compared by distance. A reranker reads question and chunk *together*, so it can notice that
the chunk really answers the question. That is more accurate but far too slow to run on every chunk, hence two stages.

## Key takeaways

- Reranking reorders (and cuts) what the retriever already found. It cannot find a chunk the retriever missed,
  so it complements the search, it does not replace it.
- Retrieve wide, keep narrow (the lesson: top 100 -> rerank -> top 20; here 5 -> 2). Fewer chunks in the prompt
  means fewer tokens (cheaper) and less distraction.
- Two kinds of reranker: a dedicated model (Cohere Rerank 3, cheap and fast) or an LLM told to sort the chunks
  (this is the lesson "LLM as a judge" applied to ranking). An LLM can be fine-tuned later on your own data.
- It adds latency and money per query. Not always needed: start without it, add it when answer quality demands it.
- LlamaIndex.TS has no `CohereRerank` or `LLMRerank`, so we wrote both (about 25 lines each).

## The code, step by step

Folder `src/reranking/`.

**`rerankers.js`**: both rerankers have the same shape: `(query, nodes, topN) -> best topN nodes`.
- `cohereRerank`: one HTTPS call to Cohere's `/v2/rerank` with the question and the chunk texts. It returns a
  relevance score per chunk, sorted. Needs `CO_API_KEY`.
- `llmRerank`: shows the LLM the question and the numbered chunks (cut to 700 characters each) and asks for the
  numbers best first as a JSON array. We parse it, ignore invalid or repeated numbers, and fall back to the
  retriever's own order if the answer is unusable. The LLM may leave irrelevant chunks out; that is a feature.

**`demo.js`**: the lesson's demo. Retrieve 5, print them, rerank to 2, print them (before/after), answer from the 2.
`RERANKER=llm|cohere`, `RETRIEVER=vector|bm25`, `LLM=openai|gemini`.

**`evaluate.js`**: hit rate and MRR with and without the reranker on the 60 questions from the rag_tuning lesson
(`LIMIT` to use fewer). It retrieves N candidates, reranks them, and compares "retriever only" vs "reranked" at
k = 1, 2, 4. Hit rate = was the right document in the top k; MRR = how high it ranked (1/rank, averaged).

Run: `LLM=gemini RETRIEVER=bm25 node src/reranking/demo.js` (add `RERANKER=cohere` with a key).

## When to use a reranker, and which

- Complex or domain-specific questions and large datasets: yes. Simple lookups: probably not.
- A small cheap model (Cohere, or a small LLM) usually does the job; a strong LLM costs more per query.
- Grow into it: basic RAG first, then Cohere or a prompted LLM, later a small LLM fine-tuned for your queries:
  collect 50+ real questions, let a strong LLM rank the chunks, check the top ones by hand, fine-tune the small model on that.

## What was and was not verified

Ran once with `LLM=gemini RETRIEVER=bm25 RERANKER=llm` (results are in comments at the bottom of the scripts):
- Demo: from 5 candidates the reranker kept #3 and #5, dropping the reference list (good) and also the first
  result (debatable). Whether the answer improved is a judgement, not a measurement.
- Evaluation, 20 questions, 10 candidates: at k=2 and k=4 hit rate 0.95 -> 1.00, MRR 0.925 -> 0.950. That is
  one question rescued out of 20: noise. BM25 is already near the ceiling on these questions, so there is little to gain.

Not verified:
- **Cohere**: no `CO_API_KEY`, so `cohereRerank` was written from Cohere's documented REST API but never called.
- **The vector retriever**: the OpenAI key is expired. The lesson's numbers (top_2 hit 0.60 ... top_10 0.80) and
  Chroma outputs were not reproduced.
- The LLM reranker uses one prompt on one model; no tuning, no larger sample.
