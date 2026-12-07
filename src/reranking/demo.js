// The lesson's demo: retrieve 5 candidates, rerank to the best 2, answer from those 2.
// Usage: [LLM=openai|gemini] [RETRIEVER=vector|bm25] [RERANKER=llm|cohere] node src/reranking/demo.js ["question"]
import { setup, makeRetriever, answerFrom, titles } from "../query_variation/common.js";
import { RERANKERS } from "./rerankers.js";

const llmName = setup();
const retriever = await makeRetriever();
const rerankerName = process.env.RERANKER ?? "llm";
const question = process.argv[2] ?? "Write about Retrieval Augmented Generation?";
console.log(`LLM=${llmName} RETRIEVER=${retriever.kind} RERANKER=${rerankerName}\nQuestion: ${question}\n`);

const candidates = await retriever.retrieve(question, 5);
console.log("BEFORE rerank (retriever order, top 5):");
candidates.forEach((n, i) => console.log(`  ${i + 1}. ${n.node.metadata?.title}  (score ${n.score?.toFixed?.(3)})`));

const top = await RERANKERS[rerankerName](question, candidates, 2);
console.log("\nAFTER rerank (top 2):");
top.forEach((n, i) => console.log(`  ${i + 1}. ${n.node.metadata?.title}  (score ${n.score.toFixed(3)})`));

console.log(`\nAnswer from the reranked 2 chunks:\n${await answerFrom(question, top)}`);

/* Results (one run: LLM=gemini gemini-3.8-flash, RETRIEVER=bm25, RERANKER=llm, k=5 -> top 2):
   BM25 order: 1 "RAG or Long-Context LLMs?", 2 "Adaptive RAG ... RAGate", 3 "FACTS ... RAG Stages, Challenges",
   4 "FACTS ... References", 5 "Adaptive RAG ... Conclusions".
   LLM reranker kept #3 then #5 and dropped the rest: the reference list (#4) is noise, which is what a reranker
   should drop, but it also dropped #1, arguably the most on-topic paper. Whether the answer got better is a judgement.
   NOT run: RERANKER=cohere (no CO_API_KEY) and RETRIEVER=vector (OpenAI key expired). The lesson's Cohere
   scores (0.997 / 0.996) and answer were not reproduced. */
