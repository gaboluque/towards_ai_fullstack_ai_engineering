import { Settings } from "llamaindex";
import { OpenAI } from "@llamaindex/openai";
import { FaithfulnessEvaluator, RelevancyEvaluator } from "llamaindex/evaluation";
import { makeLLM } from "./llms.js";
import { getIndex } from "./create_index.js";
import { loadDataset } from "./dataset.js";

// Node has no BatchEvalRunner, so: run `fn` over `items` with at most `limit` in flight.
async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: limit }, async () => {
      while (next < items.length) {
        const i = next++;
        out[i] = await fn(items[i], i);
      }
    }),
  );
  return out;
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

if (import.meta.url === `file://${process.argv[1]}`) {
  const { index } = await getIndex();
  const dataset = loadDataset();

  // Judge = strong model (gpt-5), FIXED so scores are comparable across runs.
  // Answerer = the model being evaluated, chosen with LLM=together|openai|gemini.
  const llmName = process.env.LLM ?? "openai";
  const judge = new OpenAI({ model: "gpt-5", reasoningEffort: "minimal", temperature: 1 });
  Settings.llm = makeLLM(llmName);
  console.log(`Generator: ${llmName} (${Settings.llm.metadata.model}) | Judge: gpt-5`);

  // The JS evaluators have NO `llm` option: they build an internal query engine that uses
  // the global Settings.llm. To get a separate judge we scope it with Settings.withLLM().
  const faithfulness = new FaithfulnessEvaluator();
  const relevancy = new RelevancyEvaluator();
  const judged = (fn) => Settings.withLLM(judge, fn);

  // Course limits to 20 questions to save time/cost; env vars to change.
  const questions = Object.values(dataset.queries).slice(0, Number(process.env.N ?? 20));
  const ks = (process.env.KS ?? "2,4,6,8,10").split(",").map(Number);

  const rows = [];
  for (const k of ks) {
    const queryEngine = index.asQueryEngine({ similarityTopK: k });
    const results = await mapLimit(questions, 8, async (query) => {
      const response = await queryEngine.query({ query }); // answer using top-k chunks
      // evaluateResponse() uses response.sourceNodes as the "context" to judge against
      const [f, r] = await judged(() =>
        Promise.all([
          faithfulness.evaluateResponse({ query, response }),
          relevancy.evaluateResponse({ query, response }),
        ]),
      );
      return { f: f.passing ? 1 : 0, r: r.passing ? 1 : 0 };
    });
    rows.push({
      Config: `${llmName} top_${k}`,
      Faithfulness: +mean(results.map((x) => x.f)).toFixed(2),
      Relevancy: +mean(results.map((x) => x.r)).toFixed(2),
    });
    console.log(`done top_${k}`, rows.at(-1));
  }
  console.table(rows);
}

/*
 * RESULTS (2026-11-24) — 20 questions, top-4, judge = gpt-5 (fixed), same index/dataset.
 * Run: N=20 KS=4 LLM=<together|openai|gemini> node src/open_source_llms/evaluate_response.js
 *
 *   Generator                       Faithfulness   Relevancy
 *   together  openai/gpt-oss-120b       0.95          1.00
 *   openai    gpt-5-mini                1.00          1.00
 *   gemini    gemini-3.8-flash          1.00          1.00
 *
 * Notes:
 * - Only gap is 1 of 20 faithfulness checks (a 5-point step): within noise, not a real ranking.
 * - Questions come from single chunks, so the dataset is easy and can't separate strong models.
 * - Llama 4 Scout (the course's model) is no longer serverless on Together, so gpt-oss-120b
 *   stands in as the open-weight model.
 * - Retrieval metrics don't depend on the generator (top-4: hit rate 0.92, MRR 0.76).
 */
