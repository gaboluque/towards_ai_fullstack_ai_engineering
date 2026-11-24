import { Settings } from "llamaindex";
import { OpenAI } from "@llamaindex/openai";
import { FaithfulnessEvaluator, RelevancyEvaluator } from "llamaindex/evaluation";
import { getIndex } from "./create_index.js";
import { loadDataset } from "./generate_dataset.js";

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

  // Judge = strong model (gpt-5). Answerer = cheaper model (gpt-5-mini), the one being evaluated.
  const judge = new OpenAI({ model: "gpt-5", reasoningEffort: "minimal", temperature: 1 });
  Settings.llm = new OpenAI({ model: "gpt-5-mini", reasoningEffort: "minimal", temperature: 1 });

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
      Config: `top_${k}`,
      Faithfulness: +mean(results.map((x) => x.f)).toFixed(2),
      Relevancy: +mean(results.map((x) => x.r)).toFixed(2),
    });
    console.log(`done top_${k}`, rows.at(-1));
  }
  console.table(rows);
}
