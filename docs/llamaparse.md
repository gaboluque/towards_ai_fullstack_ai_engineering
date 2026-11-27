# Parsing documents with LlamaParse

Code: `src/llamaparse/`. **Not run**: no `LLAMA_CLOUD_API_KEY` in `.env`. The code is written against
the installed `llama-cloud-services` 0.5.4 typings (`LlamaParseReader`: `loadData`, `loadJson`),
but the real responses are unverified. The course examples are Python (`llama-parse`).

## What it is

A hosted parsing service built for LLM pipelines. You send a file, it returns clean text.
Plain PDF extractors scramble tables and drop charts; LlamaParse uses LLMs to read the layout.

Key features: tables, images, multilingual text, 10+ file types (PDF, Word, PowerPoint, ePub,
HTML, XML, Keynote...), natural-language parsing instructions, JSON mode, equations as LaTeX,
continuous mode (beta: merges tables that span pages).

Pricing (course text, Sept 2024, so check): free about 7,000 pages/week. Premium costs more and adds
better headings, diagrams to Mermaid, LaTeX, image captions.

## Output modes

| Mode | Gives you | Use when |
|---|---|---|
| `markdown` | Headings, lists, tables as markdown | Straight into RAG |
| `text` | Plain text | Simple cases |
| `json` | Per page: `text`, `items` (typed blocks), `images`, tables with `rows`, `md`, `csv`, `bBox` | Custom RAG, table or figure-specific logic |

## Our Node mapping

| Course (Python) | Ours (Node) |
|---|---|
| `LlamaParse(result_type="markdown")` + `aparse(files)` | `new LlamaParseReader({resultType:"markdown"})` + `loadData(path)` |
| `get_json_result(files)` | `reader.loadJson(path)` (`.pages[i].items`) |
| `nest_asyncio` | Not needed, Node is async natively |

Files:
- `parse_markdown.js`: parse to markdown, index, answer a question.
- `parse_json.js`: page text, item type counts, first table as markdown, image sizes.
- `instructions.js`: `parsingInstruction`, plus commented premium/continuous/targetPages options.

Run (after adding the key): `node src/llamaparse/parse_markdown.js`. Reuses the sample PDF from
`src/structured_outputs/pdfs/`. Use `targetPages` to limit pages (cost) while testing.

## LlamaParse vs what we built before

| | Structured outputs (gpt-5 + schema) | LlamaParse |
|---|---|---|
| You write | A schema and chunking code | Almost nothing |
| Output | Your exact fields | Markdown or generic JSON |
| Tables/figures | Depends on your prompt | Built in |
| Cost/control | Your LLM bill | Their pages-based pricing |

Use LlamaParse for generic, messy documents; use schema extraction when you need specific fields.

## Takeaways

1. Parsing quality caps RAG quality: tables and layout break in naive extractors.
2. Markdown for RAG, JSON when you need tables, images and positions.
3. Natural-language instructions steer the output.
4. Uploads go to a third party: consider privacy and pricing.
