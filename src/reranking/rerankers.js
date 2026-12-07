// Two rerankers. Both take (query, nodes, topN) and return the best topN nodes, best first, with the
// score replaced by the reranker's score. A reranker only REORDERS candidates the retriever already found.
//
// 1) cohereRerank: Cohere Rerank 3 over its REST API. LlamaIndex.TS 0.12.1 has no CohereRerank class
//    (Python has llama-index-postprocessor-cohere-rerank), so it is a plain fetch. Needs CO_API_KEY.
// 2) llmRerank: the "LLM as a reranker" idea from the lesson. One LLM call sees the query and all candidates
//    and returns the ids ordered best to worst (what LlamaIndex Python calls LLMRerank).
import "dotenv/config";
import { Settings } from "llamaindex";

const textOf = (n) => n.node.getContent("none");

export async function cohereRerank(query, nodes, topN = 2, model = "rerank-english-v3.0") {
  const key = process.env.CO_API_KEY;
  if (!key) throw new Error("CO_API_KEY is not set (get one at dashboard.cohere.com)");
  const res = await fetch("https://api.cohere.com/v2/rerank", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ model, query, documents: nodes.map(textOf), top_n: topN }),
  });
  if (!res.ok) throw new Error(`Cohere rerank ${res.status}: ${await res.text()}`);
  const { results } = await res.json(); // [{index, relevance_score}] sorted best first
  return results.map((r) => ({ node: nodes[r.index].node, score: r.relevance_score }));
}

// Chunks are cut to maxChars each so 10-20 candidates fit in one prompt.
export async function llmRerank(query, nodes, topN = 2, maxChars = 700) {
  const docs = nodes.map((n, i) => `[${i + 1}] ${textOf(n).slice(0, maxChars).replace(/\s+/g, " ")}`).join("\n\n");
  const prompt =
    `A list of documents is below, each with a number. Rank the documents by how useful they are for ` +
    `answering the question. Question: ${query}\n\n${docs}\n\n` +
    `Reply with ONLY the document numbers, most relevant first, as a JSON array like [3,1,2]. ` +
    `Leave out documents that are not relevant at all.`;
  const res = await Settings.llm.chat({ messages: [{ role: "user", content: prompt }] });
  const text = String(res.message.content);
  let order = [];
  try { order = JSON.parse(text.match(/\[[\d,\s]*\]/)?.[0] ?? "[]"); } catch {}
  const seen = new Set();
  const picked = order.filter((i) => Number.isInteger(i) && i >= 1 && i <= nodes.length && !seen.has(i) && seen.add(i));
  // If the LLM answer was unusable, fall back to the retriever's own order instead of returning nothing.
  const ranked = picked.length ? picked.map((i) => nodes[i - 1]) : nodes;
  return ranked.slice(0, topN).map((n, r) => ({ node: n.node, score: 1 / (r + 1) }));
}

export const RERANKERS = { cohere: cohereRerank, llm: llmRerank };
