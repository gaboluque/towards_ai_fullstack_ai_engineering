// Run all strategies on the lesson's complex query and print what each retrieved/answered.
// Usage: [LLM=openai|gemini] [RETRIEVER=vector|bm25] node src/query_variation/compare.js ["question"]
import { setup, makeRetriever, defaultRag, titles } from "./common.js";
import { multiStep } from "./multi_step.js";
import { subQuestion } from "./sub_question.js";
import { hyde } from "./hyde.js";

const llmName = setup();
const retriever = await makeRetriever();
const question = process.argv[2] ?? "Write about Llama 3.1 Model, BERT and PEFT";
console.log(`LLM=${llmName} RETRIEVER=${retriever.kind}\nQuestion: ${question}\n`);

const show = (label, r) => {
  console.log(`\n================ ${label}`);
  if (r.doc) console.log(`[hypothetical doc, first 300 chars] ${r.doc.slice(0, 300)}...\n`);
  r.steps?.forEach((s, i) => console.log(`  sub-question ${i + 1}: ${s.q}\n    retrieved: ${titles(s.nodes).join(" | ")}`));
  if (r.nodes) console.log(`  retrieved: ${titles(r.nodes).join(" | ")}`);
  console.log(`\n${r.answer}`);
};

show("DEFAULT (top 3)", await defaultRag(retriever, question));
show("MULTI-STEP", await multiStep(retriever, question));
show("SUB-QUESTION", await subQuestion(retriever, question));
show("HyDE", await hyde(retriever, question));

/*
RESULTS (one run, LLM=gemini (gemini-3.8-flash), RETRIEVER=bm25, k=3, the 5.2k-chunk index, ONE query).
NOT run with the vector retriever: the OpenAI key is expired, and it is what embeds the query.
So this shows the LLM-side behaviour of each technique, not the embedding-retrieval effect the course measures.

  Query: "Write about Llama 3.1 Model, BERT and PEFT"
  DEFAULT      retrieved PEFT-checkpoint-format x2 + a RAG paper -> "no info on Llama 3.1", only a bit on BERT.
  MULTI-STEP   3 sub-questions (Llama 3.1? / BERT? / PEFT?), one per topic; the Llama 3.1 step hit the Llama 3.1
               articles. BERT step retrieved poorly (U-Net, Transformer, Agents) yet the answer still had BERT
               facts (from the Transformer article / the model's earlier-step context? not traced).
  SUB-QUESTION 6 sub-questions in one shot (3 on PEFT, one comparing Llama vs BERT); the most complete answer
               (Llama sizes, BERT base/large + MLM/NSP, PEFT methods) - but 6 retrievals instead of 3.
  HyDE         the passage mentioned all three topics, so retrieval was mixed (Adapters, Transformer, "Using LLaMA
               with TRL"); answer said "no Llama 3.1 info". Like the course: better than nothing, worse than splitting.

Take-aways (anecdotal: n=1, one LLM, BM25 not embeddings; the course's gpt-5-mini/Chroma outputs not reproduced):
 - Splitting a multi-topic question into per-topic questions is what fixed retrieval for "Llama 3.1".
 - HyDE does not help when the question has several topics: one invented passage = one blurry search.
 - Cost: default = 1 LLM call; multi-step = ~2 per step + 1; sub-question = 1 + N + 1; HyDE = 2.
*/
