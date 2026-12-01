# Search with metadata filtering

Code: `src/metadata_filtering/`. Run `build_index.js` once, then `filter_query.js`.

## The problem

With a big, mixed knowledge base (say TensorFlow and PyTorch docs in one store), a question about
PyTorch can pull back TensorFlow chunks that merely look similar. Similarity search only sees
meaning, not "which library is this from?".

The fix has two steps:

1. **Tag each chunk** with metadata (source, keywords, year...).
2. **Filter at query time**: tell the vector store "only look at chunks where `source = X`".

Fewer candidates also means less to search, so it can be faster on large stores.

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
