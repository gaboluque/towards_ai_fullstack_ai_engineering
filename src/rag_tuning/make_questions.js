// Build the frozen test set: N questions, each labelled with the document it came from.
// Usage: node src/rag_tuning/make_questions.js [N=60]      (REGENERATE=1 to redo)
// Questions are written by an LLM from a random document, so they are "easy" (derived from the
// text itself). Mix in real user questions when you have them.
import fs from "node:fs";
import { z } from "zod";
import { zodTextFormat } from "openai/helpers/zod";
import OpenAI from "openai";
import { loadDocuments, mapLimit, QUESTIONS_PATH } from "./common.js";

const N = Number(process.argv[2] ?? 60);
if (fs.existsSync(QUESTIONS_PATH) && process.env.REGENERATE !== "1") {
  console.log(`${QUESTIONS_PATH} exists (${JSON.parse(fs.readFileSync(QUESTIONS_PATH)).length} questions). REGENERATE=1 to redo.`);
  process.exit(0);
}

// Seeded shuffle so the sample is reproducible.
let seed = 42;
const rand = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
const docs = loadDocuments().filter((d) => d.text.length > 600);
for (let i = docs.length - 1; i > 0; i--) {
  const j = Math.floor(rand() * (i + 1));
  [docs[i], docs[j]] = [docs[j], docs[i]];
}

const client = new OpenAI();
const Q = z.object({ question: z.string() });
const questions = await mapLimit(docs.slice(0, N), 6, async (d) => {
  const r = await client.responses.parse({
    model: "gpt-5-mini",
    reasoning: { effort: "minimal" },
    instructions:
      "Write ONE question a student could ask that this text answers. It must make sense on its own: " +
      "never say 'the text', 'the passage', 'this document' or 'the author'. Be specific, not generic.",
    input: d.text.slice(0, 3000),
    text: { format: zodTextFormat(Q, "q") },
  });
  return { id: crypto.randomUUID(), question: r.output_parsed.question, docId: d.id_, source: d.metadata.source };
});

fs.writeFileSync(QUESTIONS_PATH, JSON.stringify(questions, null, 1));
console.log(`wrote ${questions.length} questions to ${QUESTIONS_PATH}`);
questions.slice(0, 5).forEach((q) => console.log(` [${q.source}] ${q.question}`));
