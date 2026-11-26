# Choosing an embedding model for RAG

Concept lesson; the course code (Cohere vs e5 on 14 articles) was not ported to Node.
Model names and leaderboard positions are from the course text (Sept 2025) and age fast.
Check the live MTEB leaderboard before choosing.

## Why it matters

The embedding model decides what retrieval can find. If the right chunk is not in the top-k,
no LLM can recover it. In our evals, **hit rate and MRR depend only on the embeddings**; the
generator never touches them. So the embedder deserves the same care as the LLM.

## MTEB: the public benchmark

The Massive Text Embedding Benchmark (leaderboard on Hugging Face) scores models across many
tasks: retrieval, classification, clustering, reranking, semantic similarity, summarization,
bitext mining, and more, in many languages.

- **For RAG, sort by the retrieval score**, not the overall average.
- It tells you how a model generalises, which makes it a good shortlist tool.
- It is **not** a verdict for your data. Test the shortlist on your own questions
  (our `evaluate_retriever.js`: hit rate and MRR).

## The leaderboard columns, and what each costs you

| Column | What it means | Trade-off |
|---|---|---|
| **Max tokens** | Context window of the embedder. Longer input is truncated or rejected. | Easy to overlook. Make sure your chunk size fits (ours: 512). |
| **Dimensions** | Length of each vector. | More = can capture more meaning, but more storage, memory and slower search. Matryoshka models let you shrink it (e.g. 1024 to 256) with little loss. |
| **Model size** | Parameters. | Smaller = faster, runs on weak hardware or on-device; larger = usually better quality. |
| **Score** | Result on a benchmark task. | Check the task matches yours. |
| **Memory** | RAM/GPU needed. | Unknown for closed models; shows up as cost and latency instead. |

## Open vs closed

| | Closed (OpenAI, Cohere, Gemini) | Open (Qwen3-Embedding, e5, jina, nomic, embeddinggemma, NV-Embed) |
|---|---|---|
| Setup | An API call | Download and run it yourself (or via a host) |
| Cost | Per token | Free per call, you pay for hardware |
| Privacy | Data goes to the vendor | Can stay local |
| Latency | Network round trip | Local, but depends on your hardware |
| Control | Vendor can change or retire it | Pinned weights, can fine-tune |

Open models are now competitive with, and on some tasks better than, closed ones. Domain-specific
models can beat general ones substantially (the course cites 6 to 88%, which we did not verify).

## Models mentioned

**Open:** Qwen3-Embedding (0.6B/4B/8B, 32k tokens), NV-Embed-v2 (4096 dims, 32k tokens),
jina-embeddings-v3 (8k tokens, task adapters, Matryoshka), embeddinggemma-300m (2k tokens,
on-device), e5-small-v2 (384 dims, tiny), nomic-embed-text (8k tokens).

**Closed:** OpenAI `text-embedding-3-small` / `-large` (3072 dims), Cohere Embed v4 (multimodal,
128k tokens, 256 to 1536 dims) and the v3 family (1024 dims; "light" variants 384), Google
`gemini-embedding-001` (100+ languages, 2k tokens, 768 to 3072 dims).

## Pitfalls worth remembering

1. **Query vs document embedding.** Some models embed them differently. Cohere has
   `input_type="search_document"` for indexing and `"search_query"` for queries; e5 uses
   `passage:` / `query:` text prefixes. Using the wrong one quietly hurts retrieval.
2. **Scores are not comparable across models.** In the lesson, the same query gave a top score of
   about 0.47 with Cohere and about 0.81 with e5. Each model has its own scale, so only the
   ranking matters.
3. **Changing the embedding model means re-embedding everything.** Vectors from different models
   live in different spaces (and may have different dimensions), so they cannot share an index.
   The lesson keeps one Chroma collection per model for this reason.
4. **Eyeballing one query proves little.** The lesson compares both models on a single question
   and both answer correctly. That tells you nothing about which retrieves better; a hit
   rate/MRR run on a labelled dataset does.

## How we would pick one

1. Shortlist 2 to 4 models from MTEB's retrieval column that fit your constraints (language,
   max tokens, privacy, budget, hardware).
2. Build one index per model with everything else identical (same chunks, same top-k).
3. Compare hit rate and MRR on your own question set.
4. Weigh the winner's quality gain against cost, latency, and lock-in.

## Takeaways

1. Retrieval quality is capped by the embedding model; evaluate it separately from the LLM.
2. Use MTEB (retrieval score) to shortlist, your own data to decide.
3. Check max tokens, dimensions, size and cost, not just score.
4. Open vs closed is a trade of convenience against cost, privacy and control.
5. Embed queries and documents the way the model expects, and re-embed when you switch.
