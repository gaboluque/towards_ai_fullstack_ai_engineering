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
  (url for the LLM, title for the embedder), splits with `TokenTextSplitter` (512 tokens, overlap 128),
  embeds with `text-embedding-3-small`, saves a local index.
  The course also runs LLM extractors (questions, summaries, keywords) on every chunk (about 2 hours
  in their run). We skipped that, because it does not change this experiment.
- `experiment.js`: same question at k = 2, 5, 10, 20, 30 with Gemini (1M-token context window),
  printing the answers plus a table.

## Results (one question, one run each)

| k | latency | context (words) | distinct docs | answer (words) |
|---|---|---|---|---|
| 2 | 9.8s | 640 | 2 | 139 |
| 5 | 10.5s | 1,409 | 3 | 169 |
| 10 | 9.9s | 2,755 | 5 | 190 |
| 20 | 8.4s | 5,211 | 8 | 236 |
| 30 | 6.9s | 7,131 | 10 | 314 |

What I read from it:
- Context grows linearly with k (so input cost does too).
- At k=2 the answer was already correct. Higher k gave longer, more structured answers
  (components, workflow, benefits), but no new core idea. The course saw the same: about 10 chunks
  was enough, and 30 was similar.
- Latency did **not** rise with k here. It is noisy (one run, shared API, and the response length
  matters), so do not conclude that big contexts are free. Input tokens are what you pay for.
- `distinctDocs` rises (2 to 10): more chunks means more sources, which also means more chances for
  noise. One question cannot tell us if that helped.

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
