// Answer-quality tuning: faithfulness, relevancy, latency and context size for a few pipelines.
// More expensive than retrieval tuning (answer LLM + judge LLM per question), so use few questions.
// Usage: node src/rag_tuning/tune_answers.js         (N=10 questions by default)
// Uses the saved 512/128 index from src/more_chunks (build it first).
import fs from "node:fs";
import { Settings } from "llamaindex";
import { OpenAI } from "@llamaindex/openai";
import { FaithfulnessEvaluator, RelevancyEvaluator } from "llamaindex/evaluation";
import { setupModels, loadSavedIndex, mapLimit, mean, QUESTIONS_PATH } from "./common.js";
import { ScoreJudge } from "../llm_judge/judges.js";

setupModels();
const questions = JSON.parse(fs.readFileSync(QUESTIONS_PATH, "utf8")).slice(0, Number(process.env.N ?? 10));
const index = await loadSavedIndex();

// Strong model as evaluator, scoped with Settings.withLLM (the JS evaluators have no llm option).
const evaluator = new OpenAI({ model: "gpt-5", reasoningEffort: "minimal", temperature: 1 });
const faithfulness = new FaithfulnessEvaluator();
const relevancy = new RelevancyEvaluator();

const pipelines = {
  "top-3": { similarityTopK: 3 },
  "top-10": { similarityTopK: 10 },
  "top-10 -> judge -> 3": { similarityTopK: 10, nodePostprocessors: [new ScoreJudge({ topN: 3 })] },
};

const rows = [];
for (const [name, opts] of Object.entries(pipelines)) {
  const qe = index.asQueryEngine(opts);
  const res = await mapLimit(questions, 4, async (q) => {
    const t = Date.now();
    const response = await qe.query({ query: q.question });
    const ms = Date.now() - t;
    const ctxWords = response.sourceNodes.reduce((a, n) => a + n.node.getContent("none").split(/\s+/).length, 0);
    const [f, r] = await Settings.withLLM(evaluator, () =>
      Promise.all([
        faithfulness.evaluateResponse({ query: q.question, response }),
        relevancy.evaluateResponse({ query: q.question, response }),
      ]),
    );
    return { ms, ctxWords, f: f.passing ? 1 : 0, r: r.passing ? 1 : 0 };
  });
  rows.push({
    pipeline: name,
    faithfulness: +mean(res.map((x) => x.f)).toFixed(2),
    relevancy: +mean(res.map((x) => x.r)).toFixed(2),
    avgMs: Math.round(mean(res.map((x) => x.ms))),
    avgContextWords: Math.round(mean(res.map((x) => x.ctxWords))),
  });
  console.log("done", name);
}
console.table(rows);
