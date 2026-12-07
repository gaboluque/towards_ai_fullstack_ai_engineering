// Does indexing sentences (and reading windows) find the right DOCUMENT more often than indexing 512-token chunks?
// Usage: node src/small_to_big/evaluate.js        (BM25 on both sides; no API key needed, ~seconds)
// Metric: the 60 questions in rag_tuning/eval_questions.json were each written from one document; a hit =
// a retrieved item comes from that document. Reports hit@k, MRR@10 and how much text the LLM would read.
import { QUESTIONS_PATH, rankOfDoc, retrievalMetrics, mean } from "../rag_tuning/common.js";
import { loadRetrievers } from "../hybrid_search/hybrid.js";
import { sentenceNodes, sentenceRetriever, retrieveWindows, textOf } from "./window.js";
import fs from "node:fs";

const questions = JSON.parse(fs.readFileSync(QUESTIONS_PATH, "utf8"));
const { bm25: chunkRetriever } = await loadRetrievers();
const { nodes } = sentenceNodes();
const sentRetriever = sentenceRetriever(nodes);
const READ = 3; // how many items the LLM would be given

const rows = {};
const ranks = { chunks: [], sentences: [] };
const chars = { chunks: [], windows: [] };
for (const q of questions) {
  const c = chunkRetriever.retrieve(q.question, 10);
  const s = sentRetriever.retrieve(q.question, 10);
  ranks.chunks.push(rankOfDoc(c, q.docId));
  ranks.sentences.push(rankOfDoc(s, q.docId));
  chars.chunks.push(c.slice(0, READ).reduce((a, h) => a + textOf(h.node).length, 0));
  const w = await retrieveWindows(sentRetriever, q.question, READ);
  chars.windows.push(w.reduce((a, h) => a + textOf(h.node).length, 0));
}
rows["512-token chunks"] = { ...retrievalMetrics(ranks.chunks), [`chars read (top ${READ})`]: Math.round(mean(chars.chunks)) };
rows["sentences (window shown)"] = { ...retrievalMetrics(ranks.sentences), [`chars read (top ${READ})`]: Math.round(mean(chars.windows)) };
console.log(`${questions.length} questions, ${nodes.length} sentence nodes`);
console.table(rows);

// RESULTS (one run, BM25, 60 questions, 46,169 sentence nodes):
//                            hit@1  hit@3  hit@5  hit@10  MRR@10  chars read (top 3)
//   512-token chunks         0.97   0.98   1.00   1.00    0.978   5726
//   sentences (window shown) 0.78   0.83   0.98   0.98    0.839   2551
// Sentences find the right document LESS often at the top (a lone sentence has fewer matching words than a
// whole chunk) but the LLM reads less than half the text. This benchmark favours chunks (each question was
// written from a chunk-sized passage, and only "right document" counts, not "right passage"), so it does not
// measure what small-to-big is for. Vector search (the course's setup) was NOT run: the OpenAI key is expired
// and embedding 46k sentences is a large job.
