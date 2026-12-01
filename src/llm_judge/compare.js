// Compare: plain top-3 vs top-10 reranked to 3 by an LLM judge.
// Usage: node src/llm_judge/compare.js ["question"]
// Needs the index from the previous lesson: node src/more_chunks/build_index.js
import "dotenv/config";
import { Settings, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { STORAGE } from "../more_chunks/build_index.js";
import { RankJudge, ScoreJudge } from "./judges.js";

const question = process.argv[2] ?? "Compare Retrieval Augmented Generation (RAG) and Parameter efficient Finetuning (PEFT)";

Settings.llm = new OpenAI({ model: "gpt-5-mini", temperature: 1, reasoningEffort: "minimal" });
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });

const index = await VectorStoreIndex.init({ storageContext: await storageContextFromDefaults({ persistDir: STORAGE }) });

const rank = new RankJudge({ topN: 3 });
const score = new ScoreJudge({ topN: 3 });
const engines = {
  "baseline top-3": index.asQueryEngine({ similarityTopK: 3 }),
  "top-10 -> RankJudge -> 3": index.asQueryEngine({ similarityTopK: 10, nodePostprocessors: [rank] }),
  "top-10 -> ScoreJudge -> 3": index.asQueryEngine({ similarityTopK: 10, nodePostprocessors: [score] }),
};

// Where do the chunks that reached the LLM sit in the plain top-10 similarity ranking?
const top10 = await index.asRetriever({ similarityTopK: 10 }).retrieve(question);
const rankOf = (id) => top10.findIndex((n) => n.node.id_ === id) + 1 || "-";

const rows = [];
for (const [name, qe] of Object.entries(engines)) {
  const t = Date.now();
  const res = await qe.query({ query: question });
  const ms = Date.now() - t;
  console.log(`\n=== ${name} (${ms} ms) ===`);
  for (const s of res.sourceNodes) {
    console.log(` sim-rank ${rankOf(s.node.id_)} | ${s.node.metadata.title}`);
  }
  console.log("\n" + res.message.content.slice(0, 700) + (res.message.content.length > 700 ? " ..." : ""));
  rows.push({ pipeline: name, ms, answerWords: res.message.content.split(/\s+/).length });
}
console.log("\nrank judge order (passage ids, best first):", rank.lastOrder);
console.log("score judge scores (in similarity order):", score.lastScores);
console.table(rows);

/* Results (question: RAG vs PEFT, gpt-5-mini judge, 5,203-chunk index, one run):
   baseline top-3       chunks at sim-rank 1,2,3
   RankJudge  10 -> 3   chunks at sim-rank 3,4,8   (all RAG-centred; reproduced in 2 runs on 2 indexes)
   ScoreJudge 10 -> 3   chunks at sim-rank 2,3,4
   ScoreJudge scores were coarse: 4 of 10 chunks got 0.9, so ties decided the cut.
   CAUTION: in the first run RankJudge's answer said PEFT was "not described in the excerpt"; when
   re-checked on the rebuilt index its answer covered PEFT well (15 mentions, no disclaimer). So the
   chunk choice is reproducible but its effect on the answer is NOT: one run proves little.
*/
