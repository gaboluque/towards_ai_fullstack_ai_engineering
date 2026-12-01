// Metadata filtering on Qdrant: same question, with and without filters.
// Usage: node src/metadata_filtering/filter_query.js
// Needs: Qdrant running + node src/metadata_filtering/build_index.js
// Python -> TS naming: as_query_engine(filters=...) is asQueryEngine({ preFilters }) here.
import { FilterOperator, FilterCondition } from "llamaindex";
import { setupModels, getIndex } from "./common.js";

setupModels();
const index = await getIndex();

const show = (nodes) =>
  nodes.forEach((n) =>
    console.log(`  score ${n.score?.toFixed(3)} | ${n.node.metadata.source} | ${n.node.metadata.title.slice(0, 60)}\n    keywords: ${n.node.metadata.excerpt_keywords}`));

async function run(label, question, preFilters, k = 2) {
  const t = Date.now();
  const res = await index.asQueryEngine({ similarityTopK: k, preFilters }).query({ query: question });
  console.log(`\n=== ${label} (${Date.now() - t} ms, ${res.sourceNodes?.length ?? 0} chunks) ===\nQ: ${question}`);
  show(res.sourceNodes ?? []);
  console.log("A:", res.message.content.slice(0, 600).replace(/\n+/g, "\n   "));
}

const peft = { filters: [{ key: "excerpt_keywords", operator: FilterOperator.TEXT_MATCH, value: "PEFT" }] };
const bertAndBlog = {
  filters: [
    { key: "excerpt_keywords", operator: FilterOperator.TEXT_MATCH, value: "BERT" },
    { key: "source", operator: FilterOperator.EQ, value: "tai_blog" },
  ],
  condition: FilterCondition.AND,
};

await run("1. no filter", "How Parameter efficient fine tuning (PEFT) Works?", undefined);
await run("2. keyword filter: PEFT", "How Parameter efficient fine tuning (PEFT) Works?", peft);
await run("3. keyword BERT AND source tai_blog", "Explain BERT?", bertAndBlog);
// Mismatch: the filter says BERT, the question is about PEFT -> retriever can only see BERT chunks.
await run("4. mismatch (filter BERT, question PEFT)", "Explain PEFT?", bertAndBlog);

// 5. Source filter: only blog posts, not the PEFT library docs -> different chunks for the same question.
await run("5. source = tai_blog only", "How Parameter efficient fine tuning (PEFT) Works?", {
  filters: [{ key: "source", operator: FilterOperator.EQ, value: "tai_blog" }],
});

// 6. Retrieval only (no LLM): does the filter change latency? Qdrant filters inside the search.
const q = "How does LoRA work?";
for (const [label, preFilters] of [["no filter", undefined], ["source=peft", { filters: [{ key: "source", operator: FilterOperator.EQ, value: "peft" }] }]]) {
  const r = index.asRetriever({ similarityTopK: 5, preFilters });
  await r.retrieve({ query: q }); // warm-up
  const ts = [];
  for (let i = 0; i < 5; i++) { const t = Date.now(); await r.retrieve({ query: q }); ts.push(Date.now() - t); }
  console.log(`\nretrieval only, ${label}: ${ts.join(", ")} ms`);
}

/* Results (52 docs / 339 chunks in Qdrant, k=2, gpt-5-mini):
   1 vs 2: identical. PEFT chunks already ranked top, so the keyword filter changed nothing here.
   3: BERT AND tai_blog -> 2 tai_blog chunks about BERT, good answer.
   4: mismatch -> retriever only sees BERT chunks (scores 0.21-0.23, irrelevant), BUT the answer still
      explained PEFT from the model's own knowledge. The course shows "excerpts do not mention PEFT";
      we did not reproduce that: the filter controls what is retrieved, not what the LLM says.
   5: source=tai_blog -> the same question now retrieves two blog chunks instead of the PEFT library docs.
   6: retrieval-only latency ~175 ms with or without a filter (dominated by embedding the query);
      at 339 chunks the 'less data to search' speed-up is not measurable.
   Filtering pays off when a wrong-topic chunk would otherwise outrank the right one, or to cut the search space. */
