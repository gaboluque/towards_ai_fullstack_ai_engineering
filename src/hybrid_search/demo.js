// Hybrid vs vector on a rare-term question (the lesson's "How does KOSMOS-2 work?").
// Usage: node src/hybrid_search/demo.js ["question"]      Needs: node src/more_chunks/build_index.js
import { Settings } from "llamaindex";
import { setupModels, loadRetrievers, roundRobin } from "./hybrid.js";

setupModels();
const question = process.argv[2] ?? "How does KOSMOS-2 work?";
const K = 6;
const { index, bm25, chunks } = await loadRetrievers();
console.log(`${chunks.length} chunks. Question: ${question}\n`);

const vec = await index.asRetriever({ similarityTopK: K }).retrieve({ query: question });
const kw = bm25.retrieve(question, K);
const hyb = roundRobin(vec, kw, K);

const show = (label, list) => {
  console.log(`--- ${label}`);
  list.forEach((n) => console.log(`  ${n.score?.toFixed(2).padStart(6)}  ${n.node.metadata.title.slice(0, 70)}`));
};
show("vector top 6", vec);
show("keyword (BM25) top 6", kw);
show("hybrid (round-robin) top 6", hyb);

// Answer from each context, the same way the course compares them.
for (const [label, list] of [["VECTOR", vec], ["HYBRID", hyb]]) {
  const ctx = list.map((n) => n.node.getContent("none")).join("\n\n---\n\n");
  const res = await Settings.llm.chat({
    messages: [{ role: "user", content: `Context:\n${ctx}\n\nUsing only the context, answer: ${question}` }],
  });
  console.log(`\n=== ${label} answer ===\n${res.message.content}`);
}
