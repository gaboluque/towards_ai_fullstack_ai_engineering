# Search with metadata filtering

Code: `src/metadata_filtering/`. Run `build_index.js` once, then `filter_query.js`.

## The problem, in plain words

Imagine one knowledge base holding docs for two libraries, PyTorch and TensorFlow. Both explain
"how to save a model" in almost the same words. A user asks "How do I save a model in PyTorch?".

Vector search only compares **meaning**. It has no idea that "PyTorch" is a *category*, so it can
return TensorFlow chunks that merely sound similar, and the LLM then blends both in its answer.

The fix has two steps:

1. **Label each chunk** when you store it (for example `library: pytorch`).
2. **Add a rule when searching**: "only look at chunks where `library = pytorch`".

That is all metadata filtering is: normal similarity search, restricted to the chunks whose
labels match. Fewer candidates can also mean a faster search on very large stores.

Reasons to use it:
- The wrong-topic chunk would otherwise outrank the right one (the example above).
- Your app or user already knows the source, year or product (the course's AI tutor lets users
  pick sources, and that choice becomes the filter).
- You want to cut the search space on a huge store.

## What is Qdrant?

A **vector database**: a separate program that stores chunk text, its embedding vector and its
labels (the "payload"), and answers "find the closest vectors, but only among chunks matching
this rule". Earlier lessons used Chroma or a local folder for this role.

- You run it yourself (here in Docker on port 6333) and the code talks to it over HTTP.
- The course picks it because it supports the full set of filter operators. Chroma lacks some.
- In LlamaIndex, swapping the store does not change the rest of the pipeline. That is the other
  lesson of this chapter.

## Step 1: tags from an LLM

Some tags you already have (source, url, title). Others you can generate. LlamaIndex has a
`KeywordExtractor`: for each chunk it asks an LLM for N keywords and stores them in the chunk's
metadata. Our pipeline:

`Document -> SentenceSplitter (512/128) -> KeywordExtractor (10 keywords) -> embeddings -> Qdrant`

Example chunk metadata after extraction:

```
{ source: 'tai_blog', title: 'BERT HuggingFace Model Deployment...',
  excerpt_keywords: 'KEYWORDS: BERT, HuggingFace, Kubernetes, Docker, FastAPI, ...' }
```

### How the extractor knows what to write

It does not look for specific words. For each chunk LlamaIndex sends the LLM one fixed prompt
(`defaultKeywordExtractPrompt`), read from the installed package:

```
Some text is provided below. Given the text, extract up to {maxKeywords} keywords from the text. Avoid stopwords.
---------------------
{context}
---------------------
Provide keywords in the following comma-separated format: 'KEYWORDS: <keywords>'
```

- `{maxKeywords}` is 10 (our option). `{context}` is the chunk text read with all its metadata, so
  the LLM also sees the document title and source.
- The model is whatever `Settings.llm` is: gpt-5-mini here, as in the course.
- The reply is stored as-is, which is why values start with `KEYWORDS:`.
- Nobody controls the vocabulary: the same idea may be tagged `PEFT` on one chunk and
  `parameter-efficient fine-tuning` on another, and wording can change between runs.
- You can pass your own `promptTemplate`, for example to pick from a fixed list of tags.

### The blind spot: the extractor only sees one chunk

If a chunk does not mention BERT and its title does not either, `BERT` will not be in its
keywords, even if the chunk is about BERT. We checked all 336 stored chunks:

- 17 chunks mention BERT in their text; only **14** have BERT in their keywords (3 missed).
- 3 chunks have BERT in the title and all 3 got the keyword. The title helps because it is part
  of what the LLM reads.

So a `BERT` keyword filter would drop about 3 of 17 relevant chunks here. We did not read the 3
missed chunks; they probably mention BERT only in passing.

### You can also inject labels yourself (not tested here)

Anything in a `Document`'s `metadata` is copied to every chunk cut from it and saved in Qdrant.
So you do not have to rely on the LLM. Options:

1. **Rules after splitting.** A regex per topic on each chunk's text, stored as e.g.
   `topics: "bert,peft"`. Free, instant, repeatable. Catches every chunk that names the word,
   but not chunks that are about it without saying it.
2. **Tags on the Document.** If you know a document is about BERT (title, url, a manual list),
   set it in the Document metadata. All its chunks inherit it, which also covers chunks that
   never name the topic, at the price of tagging off-topic chunks too.
3. **Combine.** Fixed tags for what you must not miss (source, library, year), LLM keywords on
   top for flexibility.

Notes: put pure filter tags in `excludedEmbedMetadataKeys` and `excludedLlmMetadataKeys` so they
do not distort the vectors or the answer (extra metadata is embedded with the chunk otherwise).
A comma-separated string with `TEXT_MATCH` is a safe format; arrays are not accepted by every
store. We have not run these variants or compared their recall with the LLM keywords.

## Step 2: Qdrant and filters

Why Qdrant: it supports the full list of filter operators (the course says Chroma lacks some).
Operators: `EQ`, `NE`, `GT`, `GTE`, `LT`, `LTE`, `IN`, `NIN`, `TEXT_MATCH` (substring/word in a text
field), `IS_EMPTY`. Combine filters with `FilterCondition.AND` / `OR`.

```js
const preFilters = {
  filters: [
    { key: "excerpt_keywords", operator: FilterOperator.TEXT_MATCH, value: "BERT" },
    { key: "source", operator: FilterOperator.EQ, value: "tai_blog" },
  ],
  condition: FilterCondition.AND,
};
const qe = index.asQueryEngine({ similarityTopK: 2, preFilters });
```

The filter runs **inside Qdrant**, together with the vector search. It is not applied after the
fact to results.

## Python to Node differences

| Course (Python) | Here (Node) |
|---|---|
| `QdrantClient(path=...)` or `":memory:"` | No embedded mode in the JS client. Run Qdrant in Docker (see README). |
| `as_query_engine(filters=filters)` | `asQueryEngine({ preFilters })` |
| `MetadataFilters(...)` class | A plain object `{ filters: [...], condition }` |
| `VectorStoreIndex.from_vector_store(vs)` | `VectorStoreIndex.fromVectorStore(vs)` (not `init`, which throws) |
| key `excerpt_keywords` | The TS extractor writes `excerptKeywords`; we copy it to `excerpt_keywords` to match the course |
| `TokenTextSplitter` | `SentenceSplitter` (see the chunking note in `docs/measuring-rag-knobs.md`) |

Package: `@llamaindex/qdrant` plus `@qdrant/js-client-rest`.

## What we ran (reduced)

The course indexes all 762 docs (1,181 chunks, ~9 min of keyword calls). We used 52 documents
(all kinds of sources, plus every tai_blog post we picked that mentions BERT or PEFT): **339 chunks,
keywords for all in 64 s**. k = 2, gpt-5-mini.

| # | Filter | Question | Result |
|---|---|---|---|
| 1 | none | How does PEFT work? | 2 chunks from the `peft` library docs |
| 2 | keyword has `PEFT` | same | **Identical** to 1: those chunks already ranked top, filter changed nothing |
| 3 | keyword `BERT` AND source `tai_blog` | Explain BERT? | 2 blog chunks about BERT, good answer |
| 4 | keyword `BERT` AND source `tai_blog` | Explain PEFT? (mismatch) | Retrieved BERT chunks only (scores ~0.21), but the LLM **still explained PEFT** |
| 5 | source `tai_blog` | How does PEFT work? | 2 *blog* chunks instead of the library docs |
| 6 | retrieval only, no filter vs `source=peft` | | ~175 ms both |

## Honest reading

- **Row 2 is the important one.** When the right chunks already win on similarity, a filter adds
  nothing. Filters earn their keep when wrong-topic chunks outrank the right ones, or when the
  user (or your app) already knows the source/year.
- **Row 4 does not match the course.** The course shows the model saying "the excerpts do not
  mention PEFT". Ours answered PEFT from its own knowledge. The filter decides what is
  *retrieved*, it does not force the LLM to refuse. If you need that, add an instruction like
  "answer only from the context".
- **Row 6:** no speed difference at 339 chunks. The time is the query embedding call. The
  "less to search" gain only shows on much larger stores; we did not measure that.
- Keywords come from an LLM, so they are noisy. We saw a `KEYWORDS:` prefix in the text; our
  `TEXT_MATCH` for a single word still works, but exact keyword lists would need cleaning.
- Filters are only as good as the tags. The course's example: a 2022 report published in 2023 is
  missed by a `year = 2022` filter. Plan for that (synonyms, ranges).
- Keywords are also embedded with the chunk (we did not exclude them), so they slightly shape
  the vectors.

## Takeaways

1. Tag chunks, then filter: it narrows the search to the right slice of a mixed knowledge base.
2. LLM keyword extraction automates tagging, at the cost of one LLM call per chunk.
3. Use a store with full operator support (Qdrant) and combine filters with AND/OR.
4. A filter limits retrieval, not what the LLM says. Test with mismatched questions.
5. Measure whether it helps: on a clean top-k, it may change nothing.
