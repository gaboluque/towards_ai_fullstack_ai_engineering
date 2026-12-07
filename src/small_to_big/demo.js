// Small-to-big demo: same question, two retrievers, same LLM.
//   A) normal chunks  : BM25 over the saved 512-token chunks, top 2 chunks
//   B) sentence window: BM25 over single sentences, top 2 sentences, each expanded to +-3 sentences
// Usage: [LLM=gemini|openai] node src/small_to_big/demo.js ["question"]
// (BM25 on both sides so it runs without an OpenAI key; the course embeds the sentences instead.)
import { MetadataMode } from "llamaindex";
import { setup, ask } from "../query_variation/common.js";
import { loadRetrievers } from "../hybrid_search/hybrid.js";
import { sentenceNodes, sentenceRetriever, retrieveWindows, textOf } from "./window.js";

setup();
const question = process.argv[2] ?? "Write about naive RAG and Speculative RAG?";
const K = 2;

const answer = (nodes) =>
  ask(
    `Context information is below.\n---------------------\n${nodes.map((n) => textOf(n.node)).join("\n\n---\n\n")}\n---------------------\n` +
      `Given the context information and not prior knowledge, answer the query.\nQuery: ${question}\nAnswer:`,
  );

const { bm25: chunkRetriever } = await loadRetrievers();
const { nodes } = sentenceNodes();
console.log(`${nodes.length} sentence nodes\n`);
const sentRetriever = sentenceRetriever(nodes);

const chunks = chunkRetriever.retrieve(question, K).map((h) => ({ ...h, node: h.node }));
console.log("=== A) normal chunks");
chunks.forEach((h, i) => console.log(` #${i + 1} [${h.node.metadata.title}] ${textOf(h.node).length} chars`));
console.log("\n" + (await answer(chunks)));

const wins = await retrieveWindows(sentRetriever, question, K);
console.log("\n=== B) sentence window");
wins.forEach((h, i) => {
  console.log(` #${i + 1} [${h.node.metadata.title}] window ${textOf(h.node).length} chars; matched sentence ${h.node.metadata.originalText.length} chars:`);
  console.log(`     "${h.node.metadata.originalText.trim().slice(0, 160)}"`);
});
console.log("\n" + (await answer(wins)));

// RESULTS (one run, LLM=gemini, BM25, top 2, the course question):
//   A) chunks (858 + 1320 chars): answered both naive and Speculative RAG from the Speculative RAG paper's
//      conclusion/prompt chunks; the answer was fuller.
//   B) windows (506 + 620 chars): matched sentences were generic ("We introduce Speculative RAG, as in Figure 1");
//      the answer covered Speculative RAG and said the context had nothing on "naive RAG".
//   Not a win for windows here: BM25 picked weaker sentences and the windows were smaller than the chunks.
//   One query, one run: anecdotal. The course's sources (sentence + window printed side by side) were not reproduced.
