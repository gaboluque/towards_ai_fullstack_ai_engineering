# Choosing data sources and the AI Tutor dataset

Mostly a concept lesson. Code: `src/ai_tutor_dataset/explore.js` (ran it; output below).
The dataset `ai_tutor_knowledge.jsonl` (6.6 MB, 762 rows) is committed because later lessons use it.
Source: https://huggingface.co/datasets/jaiganesan/ai_tutor_knowledge

## Main ideas

1. **Data choice caps RAG quality.** Think about what users will ask, find the gaps, keep it updated,
   and tell users what the bot can and cannot answer.
2. **Domain experts know the best sources.** Use them to pick sources, weight them by reliability,
   and add metadata, category labels or summaries.
3. **Sources of the tutor:** framework docs (LlamaIndex, LangChain, HF Transformers/PEFT/TRL,
   OpenAI Cookbooks), Towards AI blog posts, arXiv RAG papers, the course lessons.

## Collection choices

- Take docs from the **GitHub repos** (markdown) instead of crawling the websites.
- Build the web URL as base URL + repo path (without `.md`), so answers can cite a link.
- HF API reference `.md` files are only templates, so skip them and link to the official site.
- arXiv papers: read with a vision model (GPT-4o in the course) to keep charts and tables.
  (Ours: `src/structured_outputs/`.)

## Filtering

| Filter | Why |
|---|---|
| Token count: drop < 10 tokens, and huge docs (e.g. 1.5M tokens from notebooks with outputs) | Empty or noisy content |
| Folder selection: keep tutorials/examples, drop API refs and changelogs | Tutorials give context; link to API refs instead |
| Keyword filter for blog posts (ML, NLP, deep learning, transformers, fine-tuning, RAG) | Relevance |

## Chunking: the `retrieve_document` flag

Old way: chunk everything, retrieve top 5 chunks. Result: partial context, short answers
(a "how to fine-tune" question returned only the intro and middle of a tutorial).
New way: still 800-token chunks, 0 overlap, but each chunk is tagged `retrieve_document`:
- **True** (tutorials): retrieve the whole document.
- **False** (modular content like class methods): retrieve chunks.

## Iterate

Generate sample questions with an LLM, measure hit rate and MRR, then adjust sources and filters.

## What the dataset looks like (our run)

Fields: `tokens, doc_id, name, url, source, content`. Rows are already chunked (about 800 tokens).

| source | rows | tokens |
|---|---|---|
| openai_cookbooks | 63 | 464,745 |
| transformers | 128 | 346,474 |
| llama_index | 63 | 300,037 |
| tai_blog | 100 | 273,234 |
| langchain | 63 | 140,895 |
| peft / trl | 48 / 34 | 60,880 / 64,105 |
| 8 arXiv papers | 263 total | about 110k |

Token filter (10 to 100k): 762 to 760 rows. Our URL/name heuristic marks 189 of 760 as
`retrieve_document=true`. That is only our guess; the course tags by folder, and the dataset has no such field.

## Takeaways

1. Pick sources from the user's questions, with expert input; add metadata.
2. Get docs from repos when possible; build citable URLs.
3. Filter by tokens, folders and keywords.
4. Tag content so tutorials come back whole and reference material in pieces.
5. Evaluate and iterate on the data, not only the model.
