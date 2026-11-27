// Build a RAG pipeline from scraped/crawled pages and ask questions.
// Usage: node src/web_scraping/rag.js [scrape|crawl] "question"
import dotenv from "dotenv";
import { Document, Settings, SentenceSplitter, VectorStoreIndex } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { scrapeUrls } from "./scrape_urls.js";
import { crawl } from "./crawl.js";

dotenv.config();

// Global settings: the index and query engine pick these up automatically.
Settings.llm = new OpenAI({ model: "gpt-5-mini", temperature: 1 }); // gpt-5 needs temperature 1
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
Settings.nodeParser = new SentenceSplitter({ chunkSize: 512, chunkOverlap: 30 });

const method = process.argv[2] || "crawl";
const question = process.argv[3] || "What is an Agent?";

const pages = method === "scrape" ? await scrapeUrls() : await crawl();
// title + url as metadata so answers can cite their sources
const documents = pages.map((p) => new Document({ text: p.text, metadata: { title: p.title, url: p.url } }));
console.log(`[${method}] ${documents.length} documents`);

const index = await VectorStoreIndex.fromDocuments(documents);
const res = await index.asQueryEngine().query({ query: question });

console.log("\nANSWER:\n" + res.response);
for (const s of res.sourceNodes ?? []) {
  console.log("\nNode ID\t", s.node.id_, "\nTitle\t", s.node.metadata.title, "\nURL\t", s.node.metadata.url, "\nScore\t", s.score);
}

// RESULTS ("What is an Agent?", 5 LangChain JS docs pages, top-2 sources):
//   scrape: 5 docs, ~5.8k chars for the agents page. Good answer, scores 0.555 / 0.525.
//   crawl : 5 docs, ~58k chars for the agents page (tabbed code variants all included).
//           Good answer, scores 0.487 / 0.487. Both cite the agents page.
