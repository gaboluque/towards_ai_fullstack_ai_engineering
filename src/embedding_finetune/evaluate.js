// Retrieval evaluation (hit rate and MRR), for the base model and for base + adapter.
// For each validation question: rank all validation chunks by cosine similarity, find the rank of the chunk
// the question was written from. Hit = it is in the top k. Reciprocal rank = 1/rank (0 if missed).
export function evaluate({ queries, relevant_docs }, queryVecs, corpusIds, corpusVecs, topK = 5) {
  const results = [];
  for (const qid of Object.keys(queries)) {
    const q = queryVecs[qid];
    const scored = corpusIds.map((id, i) => {
      let s = 0;
      const d = corpusVecs[i];
      for (let k = 0; k < q.length; k++) s += q[k] * d[k];
      return { id, s };
    }).sort((a, b) => b.s - a.s);
    const rank = scored.findIndex((x) => x.id === relevant_docs[qid][0]) + 1; // 1-based, 0 if absent (cannot happen here)
    results.push({ hit: rank > 0 && rank <= topK, rr: rank > 0 && rank <= topK ? 1 / rank : 0 });
  }
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  return { hitRate: mean(results.map((r) => +r.hit)), mrr: mean(results.map((r) => r.rr)), n: results.length };
}
