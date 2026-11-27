// Part 2: PDF -> structured sections, with visual elements described by a multimodal LLM.
// Pipeline: split PDF into 5-page chunks -> send each chunk as a file to gpt-5 with a schema
// -> merge the sections -> save JSON.
// Usage: node src/structured_outputs/extract_pdf.js [path.pdf]   (default: the paper in ./pdfs)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import OpenAI from "openai";
import { PDFDocument } from "pdf-lib";
import { zodTextFormat } from "openai/helpers/zod";
import { ResearchPaperResponse, SYSTEM_INSTRUCTION } from "./paper_schema.js";

dotenv.config();
const client = new OpenAI();
const here = path.dirname(fileURLToPath(import.meta.url));
const PAGES_PER_CHUNK = 5; // keeps each request small enough to answer without truncation

// Split into in-memory chunks (no temp files to clean up, unlike the course).
async function splitPdf(file, pagesPerChunk = PAGES_PER_CHUNK) {
  const src = await PDFDocument.load(fs.readFileSync(file));
  const total = src.getPageCount();
  const chunks = [];
  for (let start = 0; start < total; start += pagesPerChunk) {
    const end = Math.min(start + pagesPerChunk, total);
    const doc = await PDFDocument.create();
    const pages = await doc.copyPages(src, Array.from({ length: end - start }, (_, i) => start + i));
    pages.forEach((p) => doc.addPage(p));
    chunks.push({ bytes: await doc.save(), pages: `${start + 1}-${end}` });
  }
  return chunks;
}

async function processChunk(chunk, name) {
  const b64 = Buffer.from(chunk.bytes).toString("base64");
  const res = await client.responses.parse({
    model: "gpt-5",
    reasoning: { effort: "minimal" },
    instructions: SYSTEM_INSTRUCTION,
    text: { format: zodTextFormat(ResearchPaperResponse, "research_paper") },
    input: [{
      role: "user",
      content: [
        { type: "input_text", text: `Extract structured content from pages ${chunk.pages}.` },
        { type: "input_file", filename: `${name}_pages_${chunk.pages}.pdf`, file_data: `data:application/pdf;base64,${b64}` },
      ],
    }],
  });
  return res.output_parsed;
}

const file = process.argv[2] ?? path.join(here, "pdfs", "2407.07858v1.pdf");
const name = path.basename(file, ".pdf");
const chunks = await splitPdf(file);
console.log(`${name}: ${chunks.length} chunks`);

const sections = [];
let meta = null;
for (const chunk of chunks) {
  console.log("  pages", chunk.pages);
  const out = await processChunk(chunk, name);
  meta ??= { source_name: out.source_name, source_id: out.source_id }; // title/ID come from the first chunk
  sections.push(...out.research_paper_data);
}

const outFile = path.join(here, `${name}_structured.json`);
fs.writeFileSync(outFile, JSON.stringify({ ...meta, research_paper_data: sections }, null, 2));
console.log(`Saved ${sections.length} sections to ${outFile}`);
