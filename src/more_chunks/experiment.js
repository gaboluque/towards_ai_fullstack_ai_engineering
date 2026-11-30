// How does the number of retrieved chunks (similarity_top_k) change the answer, cost and latency?
// Usage: node src/more_chunks/experiment.js ["question"]     (K list via KS=2,5,10,20,30)
// Needs the index: node src/more_chunks/build_index.js
import "dotenv/config";
import { Settings, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";
import { Gemini, GEMINI_MODEL_INFO_MAP } from "@llamaindex/google";
import { STORAGE } from "./build_index.js";

const question = process.argv[2] ?? "Explain how RAG works?";
const ks = (process.env.KS ?? "2,5,10,20,30").split(",").map(Number);

const model = "gemini-3.8-flash"; // same id the earlier lessons used
GEMINI_MODEL_INFO_MAP[model] ??= { contextWindow: 1_000_000 };
Settings.llm = new Gemini({ apiKey: process.env.GOOGLE_API_KEY, model, temperature: 0.1 });
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });

const storageContext = await storageContextFromDefaults({ persistDir: STORAGE });
const index = await VectorStoreIndex.init({ storageContext });

const rows = [];
for (const k of ks) {
  const qe = index.asQueryEngine({ similarityTopK: k });
  const t = Date.now();
  const res = await qe.query({ query: question });
  const ms = Date.now() - t;
  const nodes = res.sourceNodes ?? [];
  const ctxWords = nodes.reduce((a, n) => a + n.node.getContent("none").split(/\s+/).length, 0);
  const docs = new Set(nodes.map((n) => n.node.metadata.url)).size;
  rows.push({ k, ms, ctxWords, distinctDocs: docs, answerWords: res.message.content.split(/\s+/).length });
  console.log(`\n=== top_${k} ===\n${res.message.content}`);
}
console.log("\nSummary for:", question);
console.table(rows);

/* Results (question "Explain how RAG works?", gemini-3.8-flash, 512/128 chunks, 760 docs):
   k   latency  context(words)  distinct docs  answer(words)
   2    9.8s        640            2              139
   5   10.5s       1409            3              169
   10   9.9s       2755            5              190
   20   8.4s       5211            8              236
   30   6.9s       7131           10              314
   Context grows linearly with k. Answers get longer and more structured (k=30 adds a components
   section and benefits), but the core story (retriever + generator, joint fine-tuning, fewer
   hallucinations) is already complete at k=2 to 5. Latency was noisy and did NOT rise with k here
   (one run each, shared API); the cost that does rise for sure is input tokens.
*/
