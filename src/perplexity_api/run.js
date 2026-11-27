// Pipeline: CSV of tools -> Perplexity (4 questions each) -> OpenAI structured output -> tool_output.csv
// Usage: node src/perplexity_api/run.js [limit=3]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadTools } from "./tools.js";
import { researchTool } from "./perplexity.js";
import { structure } from "./structure.js";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "tool_output.csv");
const limit = Number(process.argv[2] ?? 3); // always test on a few tools first: every call costs money

const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
const HEADER = ["Tool Name", "Description", "Parent", "Languages", "Mapping", "Category", "Related Tools", "Company"];

const tools = (await loadTools()).slice(0, limit);
const rows = [];
for (const { Name } of tools) {
  try {
    const answers = await researchTool(Name);
    const context = answers.map((a) => a.answer).join("\n");
    const { info } = await structure(context);
    rows.push([Name, info.description, info.parent, info.languages.join(", "), info.mapping.join(", "),
      info.category.join(", "), info.related_tools.join(", "), info.company]);
    console.log("Processed", Name);
  } catch (e) {
    console.error(`Error processing ${Name}: ${e.message}`); // keep going on failures
  }
}

// Append if the file exists (header only once), like the course.
const exists = fs.existsSync(OUT);
const lines = rows.map((r) => r.map(esc).join(",")).join("\n");
fs.appendFileSync(OUT, (exists ? "" : HEADER.map(esc).join(",") + "\n") + (lines ? lines + "\n" : ""));
console.log(`Wrote ${rows.length} rows to ${OUT}`);
