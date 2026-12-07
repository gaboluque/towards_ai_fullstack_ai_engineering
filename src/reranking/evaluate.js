// Hit rate and MRR with and without a reranker, like the lesson: rerank the retriever's top-N candidates down
// to top_n and see if the right source doc is still there and how high it ranks.
// Usage: [LLM=gemini] [RETRIEVER=vector|bm25] [RERANKER=llm|cohere] [LIMIT=20] [CANDIDATES=10] node src/reranking/evaluate.js
import fs from "node:fs";
import { setup, makeRetriever } from "../query_variation/common.js";
import { RERANKERS } from "./rerankers.js";
import { QUESTIONS_PATH, mapLimit, rankOfDoc } from "../rag_tuning/common.js";

setup();
const retriever = await makeRetriever();
const rerank = RERANKERS[process.env.RERANKER ?? "llm"];
const N = Number(process.env.CANDIDATES ?? 10);
const questions = JSON.parse(fs.readFileSync(QUESTIONS_PATH, "utf8")).slice(0, Number(process.env.LIMIT ?? 20));
console.log(`${questions.length} questions, RETRIEVER=${retriever.kind}, RERANKER=${process.env.RERANKER ?? "llm"}, candidates=${N}`);

const base = await mapLimit(questions, 4, (q) => retriever.retrieve(q.question, N));
const reranked = await mapLimit(questions, 4, (q, i) => rerank(q.question, base[i], N));

const hit = (lists, k) => lists.filter((l, i) => { const r = rankOfDoc(l, questions[i].docId); return r !== null && r <= k; }).length / questions.length;
const mrr = (lists, k) => lists.reduce((a, l, i) => { const r = rankOfDoc(l, questions[i].docId); return a + (r !== null && r <= k ? 1 / r : 0); }, 0) / questions.length;

const rows = [];
for (const k of [1, 2, 4]) {
  rows.push({ k, method: "retriever only", hitRate: +hit(base, k).toFixed(2), MRR: +mrr(base, k).toFixed(3) });
  rows.push({ k, method: `rerank ${N}->${k}`, hitRate: +hit(reranked, k).toFixed(2), MRR: +mrr(reranked, k).toFixed(3) });
}
console.table(rows);

/* Results (one run: LLM=gemini, RETRIEVER=bm25, RERANKER=llm, 20 questions, 10 candidates):
   k=1: 0.90 / MRR 0.900 both;  k=2: 0.95 -> 1.00 (MRR 0.925 -> 0.950);  k=4: 0.95 -> 1.00 (0.925 -> 0.950).
   i.e. the reranker rescued 1 question out of 20. That is one question: noise-level, not a measurement.
   BM25 is already near ceiling on these LLM-written questions (see src/hybrid_search/evaluate.js), so there
   is little room to show a gain. NOT run: Cohere, vector retriever, the lesson's numbers (top_2 0.60 ... top_10 0.80). */
