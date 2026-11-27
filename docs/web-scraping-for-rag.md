# Scraping websites for RAG

Code lives in `src/web_scraping/` (`scrape_urls.js`, `crawl.js`, `rag.js`). Run
`node src/web_scraping/rag.js scrape|crawl "question"`.

## Two ways to get content

| | Scrape a URL list | Crawl with a browser |
|---|---|---|
| Course tool | `newspaper4k` | `Crawl4AI` (Playwright) |
| Our Node tool | `fetch` + `jsdom` + `@mozilla/readability` | `playwright` + `turndown` |
| Runs JavaScript | No | Yes |
| Output | Plain text (article extraction) | Markdown (headers, lists, code fences kept) |
| Best for | Known list of simple, static pages | JS-rendered sites, modern docs |

Both end the same way: a `Document` with `title` and `url` metadata (so answers can cite sources),
then the usual index and query engine. Only ingestion changes.

## What we measured (5 LangChain JS docs pages, "What is an Agent?")

- **Scrape:** agents page ~5.8k chars of clean text. Good answer, top scores 0.555 / 0.525.
- **Crawl:** agents page ~58k chars, 10x more. The page shows code in tabs (one per provider), and
  the browser sees all of them, so the markdown is full of repeated code. Good answer, scores
  0.487 / 0.487.
- Both answered correctly and cited the agents page. Scores are not comparable as quality
  (different chunks), and one question proves little.
- **Lesson:** more content is not better. Crawled markdown needs cleaning (we strip
  `nav/header/footer/aside/img`); without it you embed menus and logo URLs. Dedupe tab variants too.

## Practical rules

- Add a delay between requests, wrap each URL in try/catch, skip empty pages.
- Some sites block bursts or repeated IPs (crawling services rotate IPs).
- Pick the cheapest tool that works: plain fetch first, headless browser only if the text comes back thin.

## Is it legal? (grey area)

- Check the site's **Terms of Service** and **robots.txt** (which paths bots may visit).
- **Copyright** and **privacy laws** (GDPR) can apply, especially to personal data.
- Big AI companies scraped heavily; now there are lawsuits (NYT, Getty, authors) and licensing
  deals (news publishers, Shutterstock, Stack Overflow charging for data). It keeps changing.
- RAG is milder: you link back to the source and send it traffic. Still a grey area.
- **Prefer an official API or public dataset** when one exists: faster, lighter on servers, with
  explicit permission.
- Do not overload the site. Scrape only what you need.

## Takeaways

1. Scraping is just ingestion; the pipeline after it is unchanged.
2. Static pages: fetch + Readability. JS-heavy pages: headless browser + markdown.
3. Markdown keeps structure (good for chunking), but clean the noise.
4. Always store title and URL as metadata for citations.
5. Be polite and check legality; prefer APIs.
