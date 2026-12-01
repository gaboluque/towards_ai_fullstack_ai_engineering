# Measuring RAG knobs: how to tune with evidence

Code: `src/rag_tuning/`. Ran all of it. Idea: stop judging pipelines by eyeballing one answer. Build one
fixed test set, change one knob at a time, score each setting, and pick by trade-off.

## The knobs and what measures them

| Knob | Measure with | Needs re-index? |
|---|---|---|
| Chunk size / overlap | hit rate, MRR | yes |
| Embedding model | hit rate, MRR | yes |
| `similarityTopK` | hit@k rises with k; faithfulness, cost | no |
| LLM judge (`topN`, criterion) | MRR / hit@k after judging; extra cost | no |
| QA prompt template | faithfulness, correctness (retrieval unchanged) | no |
| Answer LLM | correctness, cost, latency | no |

Two layers, two price levels:
- **Retrieval metrics** (hit rate, MRR) need only embeddings. Cheap, fast, run many configs.
- **Answer metrics** (faithfulness, relevancy, correctness) need answer-LLM and evaluator-LLM calls per
  question. Run them only for the 2 to 3 configs that look best.

## The method

1. Baseline first. 2. One knob at a time, everything else identical. 3. Retrieval metrics on all configs.
4. Answer metrics on the winners. 5. Record one row per config (quality, latency, cost). 6. Pick by trade-off.
7. Keep a frozen test set (and ideally a held-out one).

## What we built (`src/rag_tuning/`)

| File | What it does |
|---|---|
| `make_questions.js` | Samples 60 random documents (seeded), asks gpt-5-mini for one self-contained question each. Saves `eval_questions.json` (committed, frozen). |
| `tune_retrieval.js` | For each chunk size (env `CHUNKS`), builds an in-memory index, retrieves top-10 for every question, reports hit@1/3/5/10, MRR@10, chunk count, build time, retrieval latency. `JUDGE=1` also tests "top-10, judge, 3". Saves `results.json`. |
| `tune_answers.js` | On the saved 512/128 index: top-3 vs top-10 vs top-10+judge, scored with faithfulness and relevancy (gpt-5 as evaluator), plus latency and context size. `N` = number of questions. |
| `common.js` | Shared helpers (index building, rank and metric functions, `mapLimit`). |

**Labels are documents, not chunks.** The older evaluation (`src/rag_evaluation`) marks one specific chunk
id as the right answer, which breaks when chunk size changes (new chunks, new ids). Here a hit means "a chunk
from the source document was retrieved". Weaker (a document may have several chunks, and some docs are
near-duplicates) but valid across any chunking.

Run: `node src/rag_tuning/make_questions.js 60`, then `JUDGE=1 node src/rag_tuning/tune_retrieval.js`
(about 8 min, mostly embedding), then `N=10 node src/rag_tuning/tune_answers.js`.

## Results (60 synthetic questions)

Retrieval, SentenceSplitter, overlap = 25% of size:

| Chunk size | Chunks | hit@1 | hit@3 | hit@10 | MRR@10 | Build | Retrieval |
|---|---|---|---|---|---|---|---|
| 256 | 10,866 | 0.97 | 1.00 | 1.00 | 0.983 | 255 s | 56 ms |
| 512 | 5,203 | 0.92 | 0.97 | 1.00 | 0.944 | 142 s | 36 ms |
| 1024 | 2,680 | 0.88 | 0.95 | 0.97 | 0.912 | 103 s | 30 ms |

LLM judge (512 chunks, retrieve 10, keep 3, `ScoreJudge`) vs plain top-3:

| Pipeline | hit@1 | hit@3 | MRR |
|---|---|---|---|
| top-3 | 0.92 | 0.97 | 0.936 |
| top-10, judge, 3 | 0.93 | 1.00 | 0.961 |

The judge adds about 0.5 s and one LLM call per question for a gain of 1 to 2 questions out of 60.

Answer quality (only 10 questions, 512 chunks):

| Pipeline | Faithfulness | Relevancy | Avg latency | Context words |
|---|---|---|---|---|
| top-3 | 1.0 | 1.0 | 6.3 s | 675 |
| top-10 | 1.0 | 1.0 | 5.7 s | 2,073 |
| top-10, judge, 3 | 1.0 | 0.9 | 7.9 s | 697 |

## How to read these results honestly

- **Smaller chunks won here (256 > 512 > 1024)**, and the gap is real in size (hit@1 0.97 vs 0.88 is about
  5 of 60 questions). But the questions are synthetic and written from the document text, which favours
  precise small chunks. Recheck with real user questions.
- **The judge gain is within noise.** 60 questions means one question moves a metric by 1.7 points. A
  difference of 1 to 2 questions does not prove the judge helps. Decide with more questions.
- **Answer metrics are saturated.** All pipelines scored about 1.0 on 10 easy questions; this test cannot
  separate them. A 0.9 relevancy is a single question. Needs more and harder questions.
- **Latency is noisy** (we saw a 30 s one-off call in another experiment), so average over many runs.
- Faithfulness and relevancy do not prove correctness. Add a reference-answer correctness check for
  important questions.

## A bug the harness exposed (and a sanity check to keep)

My first chunk-size run produced **identical numbers and the same chunk count for 256, 512 and 1024**.
That was the red flag. Cause: in this LlamaIndex.TS version `VectorStoreIndex.fromDocuments` silently
ignores both a `transformations` option and `Settings.chunkSize`/`nodeParser` (always about 6.2k chunks).
Also `TokenTextSplitter` overflows the stack on some documents here. Fix: split with `SentenceSplitter` and
build with `VectorStoreIndex.init({ nodes })`.

It also meant last lesson's saved index was never really 512/128. We rebuilt it, reran the earlier
experiments, and corrected those docs. **Sanity checks for any tuning run:**
- Print the chunk count per config; different settings must give different counts.
- If two configs give identical metrics, assume a bug before assuming "no effect".
- Re-run a surprising result once before believing it (the judge answer that "dropped PEFT" did not reproduce).

## Cost sketch

Embedding the whole dataset once is a few cents. The retrieval grid is therefore cheap; the answer metrics
(answer + evaluator calls per question per config) are what cost money, so keep `N` small and widen later.

## Takeaways

1. Tune with a frozen test set and one change at a time; never by feel.
2. Retrieval metrics first (cheap), answer metrics on the finalists.
3. Label by document if chunking will change.
4. Small test sets and synthetic questions limit what you can claim; say so.
5. Sanity-check the harness itself: identical results across configs usually mean a bug.
6. Decide on quality, latency and cost together.
