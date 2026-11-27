// Explore the AI Tutor dataset: preview, stats per source, token filters, retrieve_document tagging.
// Usage: node src/ai_tutor_dataset/explore.js
// Dataset: https://huggingface.co/datasets/jaiganesan/ai_tutor_knowledge (ai_tutor_knowledge.jsonl)
import fs from "node:fs";

const file = new URL("./ai_tutor_knowledge.jsonl", import.meta.url);
const rows = fs.readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l));

console.log("fields:", Object.keys(rows[0]));
console.log("first:", rows[0].name, "|", rows[0].source, "|", rows[0].url);

// Per-source stats
const bySource = {};
for (const r of rows) {
  const s = (bySource[r.source] ??= { docs: 0, tokens: 0 });
  s.docs++;
  s.tokens += r.tokens ?? 0;
}
console.table(bySource);

// Lesson filter 1: token thresholds (drop <10 tokens, and very large docs)
const MIN = 10, MAX = 100_000;
const kept = rows.filter((r) => r.tokens >= MIN && r.tokens <= MAX);
console.log(`token filter: ${rows.length} -> ${kept.length}`);

// Lesson idea: 800-token chunks, 0 overlap, plus a retrieve_document flag.
// Tutorials/guides (retrieve whole) vs modular reference content (retrieve chunks).
// Heuristic of ours (the course tags programmatically by folder, which we don't have).
const WHOLE = /tutorial|guide|cookbook|example|how[- ]to|lesson/i;
const tagged = kept.map((r) => ({
  ...r,
  retrieve_document: WHOLE.test(r.url) || WHOLE.test(r.name),
  chunks: Math.ceil(r.tokens / 800),
}));
const whole = tagged.filter((r) => r.retrieve_document);
console.log(`retrieve_document=true: ${whole.length}/${tagged.length}`);
console.log("approx 800-token chunks total:", tagged.reduce((a, r) => a + r.chunks, 0));

// Tutorial URLs as in the lesson: base URL + repo path.
const base = "https://framework-docs.com";
const path = "docs/tutorials/fine_tuning.md";
console.log("url build:", `${base}/${path.replace(/\.md$/, "")}`);
