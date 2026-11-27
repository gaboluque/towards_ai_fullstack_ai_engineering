// Approach 2: run the search ourselves, index the returned pages, query the index.
// More code, but the answer comes from retrieved chunks, so every answer has traceable sources.
// Usage: node src/web_search/search_index.js "search query" "question"
import { Document, SentenceSplitter, VectorStoreIndex } from "llamaindex";
import "./settings.js";
import { tavilySearch } from "./tavily.js";

export async function answerFromPages(pages, question) {
  const documents = pages
    .filter((p) => p.text)
    .map((p) => new Document({ text: p.text, metadata: { title: p.title, url: p.url } }));
  const index = await VectorStoreIndex.fromDocuments(documents, {
    transformations: [new SentenceSplitter({ chunkSize: 512, chunkOverlap: 128 })],
  });
  return index.asQueryEngine().query({ query: question });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const searchQuery = process.argv[2] || "LLaMA 4 model details and parameters details";
  const question = process.argv[3] || "How many parameters does LLaMA 4 have? List exact sizes of each variant.";
  const pages = await tavilySearch(searchQuery, 6);
  console.log(`Fetched content from ${pages.length} pages`);
  const res = await answerFromPages(pages, question);
  console.log("\n" + res.response);
  for (const n of res.sourceNodes ?? []) console.log(`Source: ${n.node.metadata.url}\nScore:  ${n.score?.toFixed(4)}\n----`);
}
