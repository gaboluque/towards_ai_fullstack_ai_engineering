# Choosing a retrieval method

Concept note, no code. It comes from a summary table in the course (use case -> recommended
method). The course gives no measurements for it, so treat it as a rule of thumb and test on
your own data.

## The table

| Use case | Method | What it does |
|---|---|---|
| Simple, organized data | **Keyword search** | Matches the literal words. Fast and exact, but misses synonyms ("car" will not find "automobile"). Good for IDs, error codes, product names. |
| Understanding meaning and context | **Embedding search** | Compares meaning through vectors, so "save a model" can find "export weights". Used in every lesson so far. |
| Need a bit of both | **Hybrid search** | Runs keyword and embedding search and merges the two rankings. Handles exact terms and paraphrases. |
| Complex, connected information | **GraphRAG** | Builds a graph of entities and relations and retrieves by following links. Suits questions that need several connected facts. Usually the most expensive to build. |
| Filtering results | **Metadata filtering** | Restricts the search to chunks whose labels match (source, year, topic). See [metadata-filtering.md](metadata-filtering.md). |
| All-in-one system | **Router** | A rule or an LLM picks which method or index to use for each question. |

## How they fit together

- **Metadata filtering is not an alternative to the others.** It narrows the pool of chunks;
  embedding, keyword or hybrid search then ranks what is left. It stacks on any of them.
- **A router sits on top.** For example: a question naming a year goes through the filtered path,
  a vague question goes to plain embedding search.
- **Pick by the question, not by fashion.** Exact identifiers favour keyword search, paraphrased
  questions favour embeddings, and mixed traffic favours hybrid.

## What we built, and what we did not

| Method | In this repo |
|---|---|
| Embedding search | Yes, every lesson |
| Metadata filtering | Yes, `src/metadata_filtering` (Qdrant) |
| Keyword search | No. Our `TEXT_MATCH` filter is only a small cousin of it. |
| Hybrid search | No (Qdrant supports it) |
| GraphRAG | No |
| Router | No |

## Honest reading

- The table is a guide to what to try first. In our own metadata-filter test, the filter changed
  nothing when similarity search already ranked the right chunks first, so the benefit depends on
  the data.
- None of the "not built" methods were run here, so nothing in this note about them is verified.

## Takeaways

1. Keyword = exact words, embedding = meaning, hybrid = both.
2. GraphRAG is for connected facts and costs more.
3. Filtering narrows the pool and combines with the rest.
4. A router chooses the method per question.
5. Measure on your own questions (see `docs/measuring-rag-knobs.md`) before committing.
