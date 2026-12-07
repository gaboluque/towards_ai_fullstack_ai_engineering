# Hybrid search: keyword + embeddings

## The problem, in plain words
Embedding search finds chunks with a similar *meaning*, but it can miss exact, rare terms
(a model name like "KOSMOS-2", an error code, a statute number). Keyword search is the opposite:
it nails exact words but knows nothing about meaning or synonyms. Hybrid search runs both and
merges the results.

## Overview
1. **Keyword search (BM25).** Build an inverted index (word -> chunks containing it). Score a chunk
   higher when it has the query's rare words (IDF), with diminishing returns for repeats and a
   correction for chunk length. Fast, exact, transparent.
2. **Embedding search.** What we already had (top-k by cosine similarity).
3. **Merge.** The course alternates the two ranked lists (vector #1, keyword #1, vector #2 ...),
   skipping duplicates. We also added Reciprocal Rank Fusion (RRF), which rewards chunks that
   *both* lists rank well.
4. **Evaluate** with hit rate and MRR, as in the earlier retrieval-evaluation lesson.

## Key takeaways
- Hybrid helps most where text is full of niche terms (model names, codes, IDs).
- Keyword search needs no embeddings, so it is cheap and fast, but it misses paraphrases.
- The merge strategy and the keyword/vector balance are knobs you tune.
- Start with embeddings; add keyword search when real queries show missing exact matches. Some
  vector databases (Weaviate, Qdrant, ...) ship hybrid search built in.

## The code, step by step (`src/hybrid_search/`)
1. `bm25.js`: LlamaIndex.TS has no keyword-table index (Python's `SimpleKeywordTableIndex`), so we
   wrote BM25 by hand: tokenize (lowercase, split on non-alphanumerics, drop stopwords), build the
   inverted index, score with the BM25 formula. Takes `retrieve(query, k)` and returns `{node, score}`.
2. `hybrid.js`: `loadRetrievers()` loads the saved 5.2k-chunk index from `src/more_chunks` and builds
   BM25 over the *same chunks*. `roundRobin()` is the course's merge; `rrf()` is the extra one.
   (The course extracts the nodes by retrieving with top-k = 100,000,000. We read the docstore.)
3. `demo.js`: the "How does KOSMOS-2 work?" comparison: top 6 from vector, keyword, hybrid, then
   an answer from each context.
4. `evaluate.js`: hit rate and MRR for vector, keyword, hybrid round-robin and hybrid RRF, k = 2..10,
   on the 60 questions from `src/rag_tuning`.

## The concepts, step by step

### Keyword search
1. **Tokenize.** Lowercase, split into words, drop filler words. "KOSMOS-2 works" becomes `kosmos, 2, works`.
2. **Inverted index.** A table from word to the chunks that contain it, like a book's index
   (`kosmos -> chunk 12, 13, 400`). A lookup is instant; we never scan every chunk.
3. **Score only the candidates** (chunks containing a query word):
   - **TF-IDF.** TF: a word repeated in a chunk suggests the chunk is about it. IDF: a word found
     in almost every chunk ("model") says little, a rare one ("kosmos") says a lot. Score = TF x IDF.
   - **BM25** is TF-IDF with two fixes. *Saturation*: the 20th repeat adds far less than the 2nd.
     *Length normalization*: long chunks are not favoured for merely containing more words.
     Constants `k1 = 1.5` and `b = 0.75` set their strength (standard defaults).

### Embedding search
Chunks are turned into vectors once; the question is turned into a vector at query time; we return
the nearest chunks (cosine similarity). Good at meaning and paraphrase, can miss rare exact terms.

### Merging the two lists
- **Round-robin** (course): alternate vector #1, keyword #1, vector #2 ... skipping duplicates.
  Simple, but gives no extra credit to a chunk both lists like.
- **RRF** (our addition): each list gives a chunk `1 / (60 + rank)` points; points add up. A chunk
  high in both lists wins, and it needs only ranks, so BM25 and cosine scores never have to be compared.

### Evaluation
For each question with a known source document, retrieve the top k. **Hit rate** = share of questions
where the right document is in the top k. **MRR** = average of `1 / rank` of the first right chunk, so
it rewards putting it first.

### `bm25.js` walk-through
- `tokenize`: lowercase, `/[a-z0-9]+/g` runs, stopwords removed.
- Constructor (runs once): per-chunk word counts (`tf`), chunk lengths and their average, and the
  inverted index (`postings`).
- `retrieve`: for each distinct query word, look up its chunks, compute IDF from how many chunks have
  it, add the BM25 term score to each chunk's running total, sort, keep top k, and return
  `{node, score}` (the same shape LlamaIndex retrievers return, so both retrievers are interchangeable).
- Why it is fast: the heavy work happens once (244 ms for 5,203 chunks); a query only touches the
  chunks listed under its few words (about 1.7 ms).

## What was and was not verified
- **Ran:** the BM25 index and search. 5,203 chunks indexed in 244 ms, ~1.7 ms per query. For
  "How does KOSMOS-2 work?" the top 3 of 6 keyword hits are the KOSMOS-2 articles, the rest are
  other multimodal-model docs. On the 60 questions, keyword-only hit rate was 0.98 at k=2 and 1.00
  from k=6.
- **Did not run:** the vector side, so no vector-vs-hybrid comparison, no answers, no hit/MRR table.
  The OpenAI key in `.env` expired (401) and query embeddings need it. Once a new key is set:
  `node src/hybrid_search/demo.js` and `node src/hybrid_search/evaluate.js`.
- **Why 0.98 is not a verdict:** the questions were generated by an LLM from a single chunk, so they
  copy that chunk's rare words, which favours keyword matching. The course's own numbers
  (hybrid hit rate 0.64 vs 0.60 at k=2, 0.86 vs 0.80 at k=10, MRR about equal) are from its 50
  questions and Python's keyword index; we have not reproduced them.
- The merge code (`roundRobin`, `rrf`) is untested beyond reading it.
