// Shared helpers for the tuning harness.
import "dotenv/config";
import { Settings, SentenceSplitter, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { loadDocuments, STORAGE } from "../more_chunks/build_index.js";

export { loadDocuments };
export const QUESTIONS_PATH = new URL("./eval_questions.json", import.meta.url).pathname;
export const RESULTS_PATH = new URL("./results.json", import.meta.url).pathname;

export const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

// Run fn over items with at most `limit` in flight (Node has no BatchEvalRunner).
export async function mapLimit(items, limit, fn) {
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

export function setupModels({ embedModel = "text-embedding-3-small" } = {}) {
  Settings.llm = new OpenAI({ model: "gpt-5-mini", temperature: 1, reasoningEffort: "minimal" });
  Settings.embedModel = new OpenAIEmbedding({ model: embedModel, embeddingBatchSize: 100 });
}

// In-memory index for a chunking config (no persistence: configs are throwaway experiments).
// NOTE: in this version VectorStoreIndex.fromDocuments ignores both a `transformations` option and
// Settings.nodeParser/chunkSize (it always produced ~6.2k chunks whatever we set; verified). So we
// split ourselves and build the index from the nodes with VectorStoreIndex.init({ nodes }).
// (TokenTextSplitter also overflows the stack on some documents here, so we use SentenceSplitter.)
export async function buildIndex({ chunkSize, chunkOverlap }) {
  const nodes = await new SentenceSplitter({ chunkSize, chunkOverlap }).getNodesFromDocuments(loadDocuments());
  return VectorStoreIndex.init({ nodes });
}

// Number of chunks (TextNodes) in an index; the docstore also holds the original Documents.
export async function countChunks(index) {
  const all = Object.values(await index.storageContext.docStore.docs());
  return all.filter((d) => d.constructor.name === "TextNode").length;
}

// The 512/128 index from the "more chunks" lesson, already saved on disk.
export async function loadSavedIndex() {
  return VectorStoreIndex.init({ storageContext: await storageContextFromDefaults({ persistDir: STORAGE }) });
}

// Which source document does a retrieved chunk come from? (label = document, so it survives re-chunking)
export const docIdOf = (n) => n.node.sourceNode?.nodeId ?? n.node.id_;

// 1-based rank of the first chunk from the expected document, or null.
export function rankOfDoc(results, docId) {
  const pos = results.findIndex((n) => docIdOf(n) === docId);
  return pos === -1 ? null : pos + 1;
}

export function retrievalMetrics(ranks, ks = [1, 3, 5, 10]) {
  const out = {};
  for (const k of ks) out[`hit@${k}`] = +mean(ranks.map((r) => (r !== null && r <= k ? 1 : 0))).toFixed(2);
  out["MRR@10"] = +mean(ranks.map((r) => (r !== null && r <= 10 ? 1 / r : 0))).toFixed(3);
  return out;
}
