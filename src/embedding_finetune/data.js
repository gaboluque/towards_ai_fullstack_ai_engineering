// Shared pieces for the embedding fine-tuning lesson: dataset split, chunking, disk cache.
import "dotenv/config";
import fs from "node:fs/promises";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document, SentenceSplitter, MetadataMode } from "llamaindex";

const here = path.dirname(fileURLToPath(import.meta.url));
export const DATA_DIR = path.join(here, "data");
const KNOWLEDGE = path.join(here, "../ai_tutor_dataset/ai_tutor_knowledge.jsonl"); // the 762-entry dataset

// Small seeded RNG so the train/validation split is the same on every run (the course's random.shuffle is not).
function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle(arr, seed = 42) {
  const rnd = mulberry32(seed);
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// 762 docs -> shuffle -> 90% train docs / 10% validation docs -> chunk each side (768 tokens, overlap 64).
// Splitting by DOCUMENT first (not by chunk) means no validation chunk shares text with a training chunk.
export async function loadNodes() {
  const rows = readFileSync(KNOWLEDGE, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const docs = shuffle(rows.map((r) => new Document({ id_: r.doc_id, text: r.content, metadata: { title: r.name } })));
  const cut = Math.floor(docs.length * 0.9);
  const splitter = new SentenceSplitter({ chunkSize: 768, chunkOverlap: 64 });
  const trainNodes = await splitter.getNodesFromDocuments(docs.slice(0, cut));
  const valNodes = await splitter.getNodesFromDocuments(docs.slice(cut));
  return { trainNodes, valNodes };
}

export const textOf = (node) => node.getContent(MetadataMode.NONE);

export async function readJson(name) {
  try { return JSON.parse(await fs.readFile(path.join(DATA_DIR, name), "utf8")); } catch { return null; }
}
export async function writeJson(name, obj) {
  await fs.mkdir(DATA_DIR, { recursive: true });
  await fs.writeFile(path.join(DATA_DIR, name), JSON.stringify(obj));
}

export async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: limit }, async () => {
    while (next < items.length) { const i = next++; out[i] = await fn(items[i], i); }
  }));
  return out;
}
