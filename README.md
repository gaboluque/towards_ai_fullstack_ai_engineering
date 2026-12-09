# Full Stack AI Engineering, in Node.js

My study repo for the [Towards AI "Full Stack AI Engineering"](https://academy.towardsai.net) course
(92 lessons, 60+ hours: prompting, advanced RAG, fine-tuning, agents, deployment).
The course code is Python (LlamaIndex, LangChain). Here I port each lesson to **Node.js**
(LlamaIndex.TS, LangChain JS) and write short notes in plain language.

This is an independent, unofficial companion. The course content belongs to Towards AI;
please enroll to follow the lessons.

## Layout

- `src/<lesson>/`: one folder per lesson, runnable scripts. Older lessons are left untouched;
  what a later lesson needs is copied forward.
- `docs/*.md`: one note per lesson (concepts, our results, what was and was not verified).

## Lessons so far

| Folder                   | Topic                                           | Notes                                                                                                          |
|--------------------------|-------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| `src/basic_rag`          | Basic RAG with LlamaIndex (14-article dataset)  |                                                                                                                |
| `src/chroma_db`          | Same RAG on a Chroma vector store               |                                                                                                                |
| `src/ingestion_pipeline` | Ingestion pipeline (transformations, caching)   |                                                                                                                |
| `src/lang_chain`         | RAG with LangChain JS                           |                                                                                                                |
| `src/rag_evaluation`     | Retrieval and generation evaluation             | [retrieval](docs/rag-retrieval-evaluation-metrics.md), [generation](docs/rag-generation-evaluation-metrics.md) |
| `src/open_source_llms`   | Open-source LLM inference (Together)            | [doc](docs/open-source-llm-inference-platforms.md)                                                             |
| `src/web_scraping`       | fetch + Readability, Playwright crawl, RAG      | [doc](docs/web-scraping-for-rag.md)                                                                            |
| `src/perplexity_api`     | Perplexity (Sonar) research pipeline to CSV     | [doc](docs/perplexity-web-api.md)                                                                              |
| `src/web_search`         | Agent + Tavily search, search-then-index        | [doc](docs/web-search-api.md)                                                                                  |
| `src/structured_outputs` | Schema-enforced JSON, PDF extraction, arXiv API | [doc](docs/structured-outputs.md)                                                                              |
| `src/llamaparse`         | LlamaParse markdown and JSON parsing            | [doc](docs/llamaparse.md)                                                                                      |
| `src/ai_tutor_dataset`   | The larger AI Tutor dataset, filtering, tagging | [doc](docs/ai-tutor-dataset.md)                                                                                |
| `src/more_chunks`        | More retrieved chunks (top-k) experiment        | [doc](docs/more-chunks-in-context.md)                                                                          |
| `src/llm_judge`          | LLM-as-a-judge reranking of retrieved chunks    | [doc](docs/llm-as-a-judge-ranking-chunks.md)                                                                   |
| `src/rag_tuning`         | Measuring RAG knobs (chunk size, top-k, judge)   | [doc](docs/measuring-rag-knobs.md)                                                                             |
| `src/metadata_filtering` | Keyword metadata + filtered search on Qdrant     | [doc](docs/metadata-filtering.md)                                                                              |
| `src/hybrid_search`      | Hybrid search: BM25 keyword + embeddings         | [doc](docs/hybrid-search.md)                                                                                   |
| `src/query_variation`    | Query variation: multi-step, sub-question, HyDE  | [doc](docs/query-variation.md)                                                                                 |
| `src/reranking`          | Reranking: Cohere Rerank and an LLM reranker     | [doc](docs/reranking.md)                                                                                       |
| `src/small_to_big`       | Small-to-big: sentence window retrieval          | [doc](docs/small-to-big.md)                                                                                    |
| `src/fine_tuning`        | Fine-tuning GPT-4o-mini (data prep, job, costs)  | [doc](docs/gpt-4o-mini-fine-tuning.md)                                                                         |
| `src/embedding_finetune` | Fine-tuning an embedding model (linear adapter)  | [doc](docs/fine-tuning-embedding-models.md)                                                                    |

Concept-only notes (no code): [multimodal LLMs in RAG](docs/multimodal-llms-in-rag.md),
[choosing embedding models](docs/choosing-embedding-models.md),
[choosing retrieval methods](docs/choosing-retrieval-methods.md),
[fine-tuning 101](docs/fine-tuning-101.md).

## Setup

Requires Node 20+ (developed on Node 26).

```bash
npm install --legacy-peer-deps   # some LlamaIndex packages have peer-dependency conflicts
npx playwright install chromium  # only for src/web_scraping/crawl.js
```

Create a `.env` file (git-ignored). Add only the keys for the lessons you run:

| Variable | Used by |
|---|---|
| `OPENAI_API_KEY` | Most lessons (LLM, embeddings, structured outputs) |
| `GOOGLE_API_KEY` | Gemini examples |
| `TOGETHER_AI_API_TOKEN` | `src/open_source_llms` |
| `PERPLEXITY_API_KEY` | `src/perplexity_api` |
| `TAVILY_API_KEY` | `src/web_search` |
| `LLAMA_CLOUD_API_KEY` | `src/llamaparse` |

Chroma-based lessons need a local server:

```bash
npx chroma run --path ./src/chroma_db   # http://localhost:8000
```

Qdrant-based lessons (`src/metadata_filtering`) need Qdrant in Docker:

```bash
docker run -d --name towards-ai-qdrant -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
```

## Running

Each script says how to run it in its first comment, for example:

```bash
node src/basic_rag/index.js
node src/web_scraping/rag.js scrape "What is LangChain?"
node src/web_search/offline_test.js          # no Tavily key needed
node src/structured_outputs/books.js
node src/ai_tutor_dataset/explore.js
```

## What is verified

Everything that needs only an OpenAI or Google key was run. Not run for lack of keys:
the Perplexity, Tavily and LlamaParse calls. Their code follows each service's documented
or typed API, and the docs say so. Treat those as untested.

## Notes

- `gpt-5` models need `temperature: 1`.
- `src/ai_tutor_dataset/ai_tutor_knowledge.jsonl` comes from
  [jaiganesan/ai_tutor_knowledge](https://huggingface.co/datasets/jaiganesan/ai_tutor_knowledge).
  One row had API keys from a blog post; they are redacted here.
- Model names and prices in the notes come from the course text and age quickly.

## License

MIT (code in this repo).
