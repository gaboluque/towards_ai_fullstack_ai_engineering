# Advanced retrieval: small-to-big (sentence window)

## The problem in plain words

A chunk is a trade-off. A **big** chunk (512 tokens) carries context, but its embedding is a blur of many
sentences, so it matches a question only roughly. A **small** chunk (one sentence) matches very precisely, but alone
it is too short for the LLM to answer from ("It improved by 12%": what improved?). A relevant word can also sit
at the end of one chunk while the explanation continues in the next.

Small-to-big takes both: **search with small pieces, read with big ones.**

## Overview

1. Split every document into **single sentences**. Each sentence is a node and is what gets indexed.
2. On each node, store a **window** in its metadata: that sentence plus the 3 sentences before and the 3 after.
3. At query time, find the best *sentences* (precise location).
4. Before the LLM sees them, **swap each sentence for its window** (enough context to answer).

The course names two related ideas: the **RecursiveRetriever / IndexNode** (a node that points to another retriever
or query engine, e.g. a table linked to a Pandas/SQL engine) and the sentence window. Only the sentence window is
coded in the lesson, and only that is built here.

## Key takeaways

- The unit you **search** and the unit you **read** do not have to be the same. That is the whole idea.
- The window size is a knob (course: 3 each side). Bigger window = more context, more tokens, more noise.
- Cost: many more nodes. 732 documents became **46,169 sentence nodes** (the 512-token index has about 5.2k chunks),
  so embedding them costs about 9x more.
- It is not a free win. Our measurement (below) found it read less text but located the right document less often.
- The lesson's own advice: no technique fits every app. Test it on your data, with a small subset first.

## The code, step by step

Folder `src/small_to_big/`.

**`window.js`**
- `sentenceNodes()`: loads the dataset, drops documents over 8000 tokens (as the course does), and runs
  `SentenceWindowNodeParser` with `windowSize: 3`. Each node's text is one sentence;
  `metadata.originalText` is that sentence and `metadata.window` is the sentence with its neighbours.
  (TS differences from Python: it is `new SentenceWindowNodeParser({...})` not `from_defaults`, and the key is
  `originalText`, not `original_text`.)
- `sentenceRetriever(nodes)`: BM25 keyword search over the sentences only.
- `retrieveWindows(retriever, query, k)`: top-k sentences, then `MetadataReplacementPostProcessor("window")`
  replaces each node's text with its window. We **clone the nodes first**, because the TS post-processor edits
  the node in place and would otherwise overwrite the stored sentence for every later query.

**`demo.js`**: the lesson's question ("naive RAG and Speculative RAG") answered twice with the same LLM: from the top 2 normal chunks, and from the top 2 sentences expanded to windows. Prints which sentence matched and how long each context is.

**`evaluate.js`**: 60 questions (from the tuning lesson), each written from one document. A *hit* means a retrieved
item comes from that document. Compares 512-token chunks with sentences, and counts how much text the LLM would read.

Run: `LLM=gemini node src/small_to_big/demo.js` and `node src/small_to_big/evaluate.js` (no OpenAI key needed).

## What was and was not verified

Run, with BM25 (keyword search) instead of embeddings:

| | hit@1 | hit@3 | hit@10 | MRR@10 | text read (top 3) |
|---|---|---|---|---|---|
| 512-token chunks | 0.97 | 0.98 | 1.00 | 0.978 | 5,726 chars |
| sentences, window shown | 0.78 | 0.83 | 0.98 | 0.839 | 2,551 chars |

- Sentences find the document less often at the top (one sentence has fewer matching words than a chunk) but the
  LLM reads under half the text.
- This test favours chunks: questions were written from a chunk-sized passage and only "right document" counts,
  not "right passage". It does not measure what small-to-big is meant to improve.
- Demo, one query: windows were not better. BM25 picked generic sentences and the windows were smaller than the
  chunks. Anecdotal.

Not verified:
- **Embedding search over sentences**, which is what the course does. The OpenAI key is expired, and embedding
  46k sentences is a big job.
- The `RecursiveRetriever` / `IndexNode` part (explained, not built).
- The course's printed sources and answer were not reproduced.

## A bug found along the way

Earlier lessons call `node.getContent("none")`. The real mode is `MetadataMode.NONE` (`"NONE"`, uppercase), and the
lowercase string falls through and returns **metadata plus text**. It affects the BM25 index text and the context
shown to the LLM in the hybrid-search, query-variation and reranking lessons (older folders are left untouched).
This lesson uses `MetadataMode.NONE`. It also means the BM25 chunk baseline above indexes title/url too.
