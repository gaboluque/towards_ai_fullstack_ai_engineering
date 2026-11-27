// JSON mode: page-level structure (text, items, tables, images with bounding boxes).
// Usage: node src/llamaparse/parse_json.js [pdfPath] [pageIndex]
import "dotenv/config";
import { LlamaParseReader } from "llama-cloud-services";

const pdf = process.argv[2] ?? "src/structured_outputs/pdfs/2407.07858v1.pdf";
const pageIdx = Number(process.argv[3] ?? 0);

if (!process.env.LLAMA_CLOUD_API_KEY) {
  console.error("Missing LLAMA_CLOUD_API_KEY. Get one at https://cloud.llamaindex.ai");
  process.exit(1);
}

const reader = new LlamaParseReader({ verbose: true });
const jsonObjs = await reader.loadJson(pdf); // one object per file, with .pages[]
const page = jsonObjs[0].pages[pageIdx];

console.log("pages:", jsonObjs[0].pages.length);
console.log("page text (first 400 chars):\n", page.text?.slice(0, 400));

// items = typed blocks: heading, text, table, ... Tables carry rows, md, csv, bBox.
const counts = {};
for (const it of page.items ?? []) counts[it.type] = (counts[it.type] ?? 0) + 1;
console.log("item types on this page:", counts);

const table = jsonObjs[0].pages.flatMap((p) => p.items ?? []).find((i) => i.type === "table");
if (table) console.log("first table as markdown:\n", table.md);
console.log("images on this page:", page.images?.map((i) => ({ name: i.name, w: i.width, h: i.height })));
