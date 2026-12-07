// Hit rate and MRR: vector vs keyword vs hybrid, on the 60 questions from src/rag_tuning (question -> source doc).
// Usage: node src/hybrid_search/evaluate.js      (LIMIT=30 to use fewer questions)
// Needs: node src/more_chunks/build_index.js and node src/rag_tuning/make_questions.js
import fs from "node:fs";
import { setupModels, loadRetrievers, roundRobin, rrf, mapLimit, rankOfDoc } from "./hybrid.js";
import { QUESTIONS_PATH } from "../rag_tuning/common.js";

setupModels();
const questions = JSON.parse(fs.readFileSync(QUESTIONS_PATH, "utf8")).slice(0, Number(process.env.LIMIT ?? 60));
const { index, bm25, chunks, keywordBuildMs } = await loadRetrievers();
console.log(`${questions.length} questions, ${chunks.length} chunks, keyword index built in ${keywordBuildMs} ms`);

// Retrieve once at k=10 per retriever; the lists for smaller k are prefixes (round-robin and RRF depend on k, so merged below).
const vr = index.asRetriever({ similarityTopK: 10 });
const vecLists = await mapLimit(questions, 8, (q) => vr.retrieve({ query: q.question }));
const t = Date.now();
const kwLists = questions.map((q) => bm25.retrieve(q.question, 10));
const kwMs = ((Date.now() - t) / questions.length).toFixed(1);

const hit = (lists, k) => lists.filter((l, i) => { const r = rankOfDoc(l, questions[i].docId); return r !== null && r <= k; }).length / questions.length;
const mrr = (lists, k) => lists.reduce((a, l, i) => { const r = rankOfDoc(l, questions[i].docId); return a + (r !== null && r <= k ? 1 / r : 0); }, 0) / questions.length;

const rows = [];
for (const k of [2, 4, 6, 8, 10]) {
  const variants = {
    vector: vecLists.map((l) => l.slice(0, k)),
    keyword: kwLists.map((l) => l.slice(0, k)),
    "hybrid round-robin": vecLists.map((l, i) => roundRobin(l.slice(0, k), kwLists[i].slice(0, k), k)),
    "hybrid RRF": vecLists.map((l, i) => rrf([l.slice(0, k), kwLists[i].slice(0, k)], k)),
  };
  for (const [name, lists] of Object.entries(variants)) rows.push({ k, retriever: name, hitRate: +hit(lists, k).toFixed(2), MRR: +mrr(lists, k).toFixed(3) });
}
console.table(rows);
console.log(`keyword search: ${kwMs} ms per query (in-memory BM25)`);

/* Results: NOT RUN for vector/hybrid. The OpenAI key in .env expired (401), and query embeddings need it.
   What did run (keyword only, BM25, same 60 questions, 5,203 chunks, hit = right source doc in top k):
   k=2: 0.98   k=4: 0.98   k=6..10: 1.00;  index build 244 ms, ~1.7 ms per query.
   Caution: the questions were written by an LLM from one chunk, so they reuse that chunk's rare words.
   That flatters keyword search. Do not read 0.98 as "keyword beats vector" without the vector numbers. */
