// The lesson's cost argument as code. Prices are the lesson's (September 2024), USD per 1M tokens.
// Check current prices before relying on this; they change.
//
// Usage: node src/fine_tuning/costs.js [questionsPerDay=10000] [promptTokens=2000]
import { prepare } from "./dataset.js";

export const PRICE = {
  "gpt-4o":                { input: 2.5, output: 10 },
  "gpt-4o-mini":           { input: 0.15, output: 0.6 },
  // Using a fine-tuned gpt-4o-mini costs more than the base model: $0.30 in / $1.20 out.
  "ft:gpt-4o-mini":        { input: 0.3, output: 1.2 },
  // Training price per 1M training tokens (tokens in the file x epochs).
  "train:gpt-4o-mini":     { perMillion: 3 },
};

const usd = (n) => `$${n.toFixed(2)}`;

export function monthlyInputCost(model, questionsPerDay, promptTokens) {
  const perDay = (questionsPerDay * promptTokens / 1e6) * PRICE[model].input;
  return { perDay, perMonth: perDay * 30 };
}

export function trainingCost(fileTokens, epochs) {
  return (fileTokens * epochs / 1e6) * PRICE["train:gpt-4o-mini"].perMillion;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const q = Number(process.argv[2] ?? 10000);
  const p = Number(process.argv[3] ?? 2000);
  console.log(`${q} questions/day x ${p} prompt tokens = ${(q * p / 1e6)}M input tokens/day (output cost ignored, as in the lesson)\n`);
  for (const m of ["gpt-4o", "gpt-4o-mini", "ft:gpt-4o-mini"]) {
    const c = monthlyInputCost(m, q, p);
    console.log(`${m.padEnd(16)} ${usd(c.perDay).padStart(8)}/day  ${usd(c.perMonth).padStart(9)}/month`);
  }
  const { tokens } = await prepare("question_answers_data_100.jsonl");
  console.log(`\nTraining file: ${tokens} tokens`);
  for (const e of [2, 3, 4]) console.log(`  ${e} epochs -> ${usd(trainingCost(tokens, e))}`);
  const saved = monthlyInputCost("gpt-4o", q, p).perMonth - monthlyInputCost("ft:gpt-4o-mini", q, p).perMonth;
  console.log(`\nMonthly saving, gpt-4o -> fine-tuned mini: ${usd(saved)}`);
}
