import "dotenv/config";
import { LLM_FACTORIES, makeLLM } from "./llms.js";

// Same prompt for every model so outputs have roughly the same length.
const PROMPT =
  "List the 50 states in the United States of America. Write their names in a comma-separated list and nothing else.";
const RUNS = Number(process.env.RUNS ?? 3);

const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

const rows = [];
for (const name of Object.keys(LLM_FACTORIES)) {
  const llm = makeLLM(name);
  const times = [];
  let text = "";
  for (let i = 0; i < RUNS; i++) {
    const t0 = performance.now();
    text = (await llm.complete({ prompt: PROMPT })).text;
    times.push((performance.now() - t0) / 1000);
  }
  rows.push({
    Model: `${name} (${llm.metadata.model})`,
    "Median (s)": +median(times).toFixed(2),
    "All runs (s)": times.map((t) => t.toFixed(2)).join(" / "),
    "States returned": text.split(",").filter((s) => s.trim()).length,
  });
}
console.table(rows);

/*
 * RESULTS (2026-11-24) — "list the 50 states" prompt, 3 runs each, all returned 50 states.
 * Run: node src/open_source_llms/speed_test.js
 *
 *   Model                              Median    Runs
 *   together  openai/gpt-oss-120b      2.12 s    2.12 / 2.13 / 1.99
 *   openai    gpt-5-mini               2.56 s    2.96 / 2.56 / 2.36
 *   gemini    gemini-3.8-flash         6.55 s    6.55 / 6.82 / 3.91
 *
 * Notes:
 * - Differs from the course (Gemini was as fast as Together there). Latency depends on model
 *   version, server load and settings; the course disabled Gemini thinking (thinking_budget=0),
 *   which we did not — a possible, unverified cause of the slower Gemini here.
 * - Together vs OpenAI (<0.5 s) is within noise; the ~3x gap to Gemini is not.
 * - Measures total time for a short answer, not time-to-first-token or throughput.
 */
