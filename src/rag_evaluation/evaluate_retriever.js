import { getIndex } from "./create_index.js";
import { loadDataset } from "./generate_dataset.js";

// For one question: where (1-based) does the expected chunk appear? null = not retrieved.
function rankOfExpected(retrievedIds, expectedIds) {
  const pos = retrievedIds.findIndex((id) => expectedIds.includes(id));
  return pos === -1 ? null : pos + 1;
}

// hit rate = share of questions whose expected chunk is in the top-k
// MRR (Mean Reciprocal Rank) measures how high up the list the first correct chunk appears, averaged over all questions.
export function scoreRanks(ranks, k) {
  const inTopK = ranks.map((r) => (r !== null && r <= k ? r : null));
  const hitRate = inTopK.filter((r) => r !== null).length / ranks.length;
  const mrr = inTopK.reduce((sum, r) => sum + (r ? 1 / r : 0), 0) / ranks.length;
  return { hitRate, mrr };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { index } = await getIndex();
  const dataset = loadDataset();
  const questionIds = Object.keys(dataset.queries);
  const ks = [2, 4, 6, 8, 10];

  // A top-k result list is just the first k entries of a bigger list, so retrieve once
  // at the largest k and score every smaller k from it (saves 4/5 of the embedding calls).
  const retriever = index.asRetriever({ similarityTopK: Math.max(...ks) });
  const ranks = await Promise.all(
    questionIds.map(async (qid) => {
      const results = await retriever.retrieve({ query: dataset.queries[qid] });
      const resultIds = results.map((r) => r.node.id_);

      return rankOfExpected(resultIds, dataset.relevant_docs[qid]);
    }),
  );

  console.table(
    ks.map((k) => {
      const { hitRate, mrr } = scoreRanks(ranks, k);
      return { Retriever: `top_${k}`, "Hit Rate": +hitRate.toFixed(2), MRR: +mrr.toFixed(3) };
    }),
  );
  console.log("rank of expected chunk per question:", ranks.map((r) => r ?? "-").join(" "));
}
