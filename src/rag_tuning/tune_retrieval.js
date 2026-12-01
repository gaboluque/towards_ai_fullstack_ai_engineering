// Retrieval tuning: compare chunk sizes (and optionally an LLM judge) with hit rate and MRR.
// Cheap: only embeddings (+ one judge call per question if JUDGE=1). No answer LLM involved.
// Usage: node src/rag_tuning/tune_retrieval.js
//   CHUNKS=512,256,1024   chunk sizes to try (overlap = 25% of chunk size); JUDGE runs on the first
//   LIMIT=60              number of questions to use
//   JUDGE=1               also test "top-10 -> ScoreJudge -> 3" on the first chunk size
// Needs: node src/rag_tuning/make_questions.js
import fs from "node:fs";
import { setupModels, buildIndex, countChunks, mapLimit, rankOfDoc, retrievalMetrics, mean, QUESTIONS_PATH, RESULTS_PATH } from "./common.js";
import { ScoreJudge } from "../llm_judge/judges.js";

setupModels();
const questions = JSON.parse(fs.readFileSync(QUESTIONS_PATH, "utf8")).slice(0, Number(process.env.LIMIT ?? 60));
const sizes = (process.env.CHUNKS ?? "512,256,1024").split(",").map(Number);
console.log(`${questions.length} questions, chunk sizes: ${sizes.join(", ")}`);

const rows = [];
for (const [si, chunkSize] of sizes.entries()) {
  const chunkOverlap = Math.round(chunkSize / 4);
  const t0 = Date.now();
  const index = await buildIndex({ chunkSize, chunkOverlap });
  const buildS = ((Date.now() - t0) / 1000).toFixed(0);
  const nChunks = await countChunks(index);

  // Retrieve once at k=10; smaller k are prefixes of the same list.
  const retriever = index.asRetriever({ similarityTopK: 10 });
  const t1 = Date.now();
  const pools = await mapLimit(questions, 8, (q) => retriever.retrieve({ query: q.question }));
  const retrMs = Math.round((Date.now() - t1) / questions.length);
  const ranks = pools.map((res, i) => rankOfDoc(res, questions[i].docId));
  rows.push({ config: `chunk ${chunkSize}/${chunkOverlap}`, chunks: nChunks, buildS, retrMs, ...retrievalMetrics(ranks) });
  console.log("done", rows.at(-1).config);

  if (si === 0 && process.env.JUDGE === "1") {
    const judge = new ScoreJudge({ topN: 3 });
    const t2 = Date.now();
    const judged = await mapLimit(questions, 6, (q, i) => judge.postprocessNodes(pools[i], q.question));
    const judgeMs = Math.round((Date.now() - t2) / questions.length);
    const jr = judged.map((res, i) => rankOfDoc(res, questions[i].docId));
    // For a fair comparison, same pool cut to the plain top-3.
    const base3 = pools.map((res, i) => rankOfDoc(res.slice(0, 3), questions[i].docId));
    const m = (r) => retrievalMetrics(r, [1, 3]);
    rows.push({ config: `chunk ${chunkSize} top-3 (no judge)`, chunks: nChunks, retrMs, ...m(base3) });
    rows.push({ config: `chunk ${chunkSize} top-10 -> judge -> 3`, chunks: nChunks, retrMs: retrMs + judgeMs, ...m(jr) });
  }
}
console.table(rows);
fs.writeFileSync(RESULTS_PATH, JSON.stringify({ when: new Date().toISOString(), questions: questions.length, rows }, null, 1));
console.log("saved", RESULTS_PATH);
