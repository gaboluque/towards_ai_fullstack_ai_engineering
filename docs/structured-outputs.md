# Structured outputs: JSON from LLMs, and PDFs into RAG data

Code: `src/structured_outputs/` (`books.js`, `paper_schema.js`, `extract_pdf.js`, `arxiv_api.js`).
Run: `node src/structured_outputs/books.js`, `... extract_pdf.js`, `... arxiv_api.js`.
The sample PDF (`pdfs/2407.07858v1.pdf`, arXiv 2407.07858) is committed; to fetch another paper
use `https://arxiv.org/pdf/<id>` and pass its path to `extract_pdf.js`.

## What and why

Structured output = the model answers in a fixed schema (JSON) instead of free text.
For RAG it matters twice: apps can parse answers reliably, and **extra structure and metadata in
the knowledge base** enables metadata filtering, hybrid search and GraphRAG later.

## Three ways to get JSON, from weakest to strongest

1. **Prompt only** (+ few-shot examples): "answer in this JSON format". Works for simple cases,
   but nothing guarantees it; you must validate and retry.
2. **Schema-enforced structured outputs**: pass a schema to the API; the response is guaranteed
   to match it and comes back parsed and typed. Less prompt, no validation code, no retries.
3. **Skip the LLM when you can**: if the source has an API, use it (see below).

Tip: for structuring, use low temperature or `reasoning_effort: "minimal"`; it is formatting, not thinking.
Not every model supports structured outputs; check the docs.

Results in `books.js` (gpt-5, top-10 books): both ways returned a usable object; with the schema,
`yearPublished` came back as a real number (1605), and the shape is guaranteed rather than hoped for.

## PDFs to structured sections (extract_pdf.js)

Pipeline: split the PDF into **5-page chunks** -> send each chunk as a file to gpt-5 with a schema
-> merge the sections -> save JSON. The model reads text and **describes figures, tables and
charts** (multimodal ingestion, as in the multimodal lesson).

Schema: `source_name`, `source_id` (arXiv ID), and a list of `{content_title, content}` sections.

Result on the NVIDIA "FACTS" RAG paper (8 pages, 2 chunks, ~1 minute): **21 sections**, including
numbered sections and 7 figure descriptions. Example (Figure 3): caption, a description of the bar
chart and latency table, and the trend from the text. Each section is a ready-made chunk for a
vector DB, with a title for metadata.

Why chunk by pages: one huge request can truncate or miss details; small ranges stay accurate and
cheap to retry. Trade-off: title and ID come from the first chunk only; sections that span a chunk
boundary may be split.

## Node mapping

| Course (Python) | Ours |
|---|---|
| Pydantic | `zod` + `zodTextFormat` (`openai/helpers/zod`) |
| `responses.parse(text_format=Model)` | `responses.parse({ text: { format: zodTextFormat(Schema, name) } })`, read `output_parsed` |
| `pypdf` split to temp files | `pdf-lib`, chunks kept in memory (no cleanup step) |
| `input_file` base64 | same |

Zod note: optional fields must be `.nullable()`, not `.optional()`, for structured outputs.

## Better when available: use the API (arxiv_api.js)

arXiv's free API returns title, authors (38 for this paper), date and abstract as XML, with no
LLM, no cost, and no scraping load on servers. The LLM pipeline is for what the API does not
give you: the full text by section and figure descriptions. Often you combine both.

## Costs and limits

- Token-heavy: whole PDF pages are sent. Pilot on one paper first.
- Complex or deeply nested schemas reduce accuracy; keep them flat.
- Custom pipelines give control but need error handling and maintenance. Alternatives:
  Amazon Textract (forms/tables/handwriting), Unstructured.io (clean PDFs/emails/web into
  structured elements), Instructor (typed LLM outputs across providers).
- The extraction is "verbatim" by prompt but not verified: spot-check against the PDF.

## Takeaways

1. Prefer schema-enforced outputs over prompt-only JSON.
2. Structured, titled sections make better RAG chunks and enable metadata filtering.
3. A multimodal LLM can turn PDFs (text + figures) into clean structured data.
4. If an API gives the data, use it; use the LLM for the rest.
5. Pilot on one document; this is the expensive part.
