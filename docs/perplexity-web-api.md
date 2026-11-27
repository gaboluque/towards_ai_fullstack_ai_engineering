# Perplexity web API: building a dataset with a search LLM

Code: `src/perplexity_api/` (`tools.js`, `perplexity.js`, `structure.js`, `run.js`, `cost.js`).
Run: `node src/perplexity_api/run.js 3` (first 3 tools; needs `PERPLEXITY_API_KEY` in `.env`).

## Idea

Crawling and embedding whole websites (previous lesson) is slow and costly. Instead, ask a
**search-backed LLM (Perplexity Sonar)** targeted questions per tool, then store the answers as
structured rows (CSV/JSON) that can later fill a vector DB.

## Pipeline

1. **Read** the tool list (371 rows from a Google Sheet CSV).
2. **Ask Perplexity** 4 questions per tool: description, parents + languages, related tools,
   company + open source.
3. **Structure with OpenAI**: concatenate the 4 answers and ask `gpt-5` for a typed object
   (description, parent, languages, mapping, category, related_tools, company).
4. **Write** one row per tool to `tool_output.csv`.

Why two models: Perplexity is good at fresh web facts but messy in format; OpenAI is good at
consistent structure. Each does what it is best at.

## Node mapping

| Course (Python) | Ours |
|---|---|
| `llama-index-llms-perplexity` | plain `fetch` to `https://api.perplexity.ai/chat/completions` (OpenAI-compatible) |
| Pydantic model | `zod` schema + `zodResponseFormat` from the `openai` SDK |
| LlamaIndex `Workflow` (2 steps) | two plain async functions; a workflow adds nothing for a linear flow |
| `csv.DictReader` / `csv.writer` | `csv-parser` / manual escaped write |

Structured outputs guarantee valid JSON matching the schema, so we skip the course's
`json.loads` fallback. We use `reasoning_effort: "minimal"` on gpt-5: formatting needs no deep thinking.

## Cost (400 tools)

| | Calculation | Cost |
|---|---|---|
| Perplexity sonar | 1,600 requests x $5/1k + 1.4M tokens x $1/1M | ~$9.40 |
| OpenAI gpt-5 | 600k in x $1.25/1M + 100k out x $10/1M | ~$1.75 |
| **Total** | | **~$11** |

- The per-request fee ($8) dominates Perplexity's cost, not the tokens.
- The course text has a typo in the OpenAI subtotal ($0.75 + $1.00 = $1.75, not "$2.00 + $1.00").
- Test on 3 to 10 tools first. `node src/perplexity_api/cost.js 400` recomputes this.

## Reliability warning

Perplexity is itself RAG, so it can still hallucinate, pick weak sources, or take facts out of
context. Treat its output as a draft: spot-check rows, and use `search_domain_filter` (max 3
domains) or `search_recency_filter` to steer sources. Field descriptions in the schema and
"leave empty if not in the context" reduce invented values in the structuring step.

## Status

Tested: sheet loading (371 rows), the structuring step (canned TensorFlow text returned a clean,
valid object), and the cost script. **Not run end to end**: there is no `PERPLEXITY_API_KEY` in
`.env`, so `perplexity.js` has not hit the real API and its response shape is unverified.

## Takeaways

1. A search LLM can replace crawling when you need targeted facts, at a few cents per tool.
2. Split the job: retrieve facts with one model, format them with another.
3. Use schema-enforced structured outputs instead of parsing free text.
4. Always pilot on a handful of items; cost scales with requests.
5. Search-LLM output is not ground truth; verify before trusting it in a RAG knowledge base.
