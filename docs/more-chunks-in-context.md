# More input context: experimenting with more chunks

Code: `src/more_chunks/`. Ran both scripts. Index storage is git-ignored (about 200 MB); rebuild with
`node src/more_chunks/build_index.js` (about 18 min, a few cents of embeddings).

## The idea

Easiest way to raise the odds that the right information reaches the LLM: retrieve more chunks
(`similarityTopK`) or use bigger chunks. Trade-offs:

| More context gives | But costs |
|---|---|
| Better chance the answer is in the prompt, especially when it is spread over several chunks | More input tokens (money), more latency |
| | Risk of confusion by irrelevant text ("Lost in the Middle": models miss info buried in long input) |

There is no universal best k. It depends on the data and the type of question: if the top chunk
usually has the answer, extra chunks add nothing; if similarity search struggles, more chunks help.

## What we built

- `build_index.js`: loads the AI Tutor dataset (762 docs) into `Document`s with metadata
  (url for the LLM, title for the embedder), splits into 512-token chunks with overlap 128 (`SentenceSplitter`, 5,203 chunks),
  embeds with `text-embedding-3-small`, saves a local index.
  The course also runs LLM extractors (questions, summaries, keywords) on every chunk (about 2 hours
  in their run). We skipped that, because it does not change this experiment.
- `experiment.js`: same question at k = 2, 5, 10, 20, 30 with Gemini (1M-token context window),
  printing the answers plus a table.

## Results (one question, one run each)

| k | latency | context (words) | distinct docs | answer (words) |
|---|---|---|---|---|
| 2 | 7.2s | 352 | 1 | 148 |
| 5 | 9.7s | 1,196 | 3 | 186 |
| 10 | 30.7s (outlier) | 2,479 | 5 | 245 |
| 20 | 11.7s | 4,959 | 7 | 208 |
| 30 | 11.3s | 6,868 | 9 | 300 |

What I read from it:
- Context grows roughly linearly with k (so input cost does too).
- At k=2 the answer was already correct. Higher k gave longer, more structured answers, but no new core
  idea. The course saw the same: about 10 chunks was enough.
- Latency is noisy (a 30 s one-off at k=10), so do not read anything into it. Input tokens are what you pay for.
- `distinctDocs` rises (1 to 9): more chunks means more sources, so more chances for noise, too.

**Correction (found later):** the first version of this lesson ran on an index that was NOT 512/128.
In this LlamaIndex.TS version, `VectorStoreIndex.fromDocuments` silently ignores both a `transformations`
option and `Settings.chunkSize` (it produced 6,162 default-sized chunks whatever we set). `build_index.js`
now splits explicitly and builds the index from nodes; the numbers above are from the rebuilt index.
The picture did not change. Lesson: **always check the chunk count** of the index you built.

## Caveats

- One question, no quality metric. To decide properly, run the hit rate/MRR and faithfulness/relevancy
  evaluations from earlier lessons across several k values.
- Course used `gemini-2.5-flash`; our earlier lessons use the id `gemini-3.8-flash`, so we kept that.
- Our index has no LLM-extracted metadata, so numbers will differ from the course's.

## Takeaways

1. `similarityTopK` is the simplest knob for context size. Always tune it, never assume.
2. More chunks is not always better: cost grows linearly, and long input can bury the answer.
3. Use more chunks when answers are spread across documents or retrieval is weak.
4. Measure with your own questions and evals, not by eyeballing one answer.
5. A huge context window (1M tokens) makes it possible, not wise, to stuff everything in.
