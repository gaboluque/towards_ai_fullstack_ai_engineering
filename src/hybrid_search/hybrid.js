// Hybrid retrieval = run a vector retriever and a keyword retriever, then merge the two ranked lists.
import { loadSavedIndex } from "../rag_tuning/common.js";
import { BM25Retriever } from "./bm25.js";

export { setupModels, mapLimit, docIdOf, rankOfDoc, retrievalMetrics } from "../rag_tuning/common.js";

// The course's merge: alternate vector#1, keyword#1, vector#2, keyword#2 ... skipping duplicates.
export function roundRobin(vectorNodes, keywordNodes, max) {
  const out = [];
  const seen = new Set();
  const add = (n) => n && !seen.has(n.node.id_) && (seen.add(n.node.id_), out.push(n));
  for (let i = 0; i < Math.max(vectorNodes.length, keywordNodes.length); i++) {
    add(vectorNodes[i]);
    add(keywordNodes[i]);
  }
  return out.slice(0, max);
}

// Reciprocal Rank Fusion: score = sum 1/(60 + rank) over the lists a chunk appears in. A chunk both
// lists like beats one only one list likes. (Not in the course; the usual "smarter" merge.)
export function rrf(lists, max, c = 60) {
  const score = new Map();
  const byId = new Map();
  for (const list of lists) {
    list.forEach((n, r) => {
      byId.set(n.node.id_, n);
      score.set(n.node.id_, (score.get(n.node.id_) ?? 0) + 1 / (c + r + 1));
    });
  }
  return [...score].sort((a, b) => b[1] - a[1]).slice(0, max).map(([id]) => byId.get(id));
}

// Load the saved 5.2k-chunk index and build the keyword index from the same chunks.
export async function loadRetrievers() {
  const index = await loadSavedIndex();
  const docs = Object.values(await index.storageContext.docStore.docs());
  const chunks = docs.filter((d) => d.constructor.name === "TextNode");
  const t = Date.now();
  const bm25 = new BM25Retriever(chunks);
  const keywordBuildMs = Date.now() - t;
  return { index, chunks, bm25, keywordBuildMs };
}
