// Shared pieces for the query-variation lesson.
// LlamaIndex.TS has no StepDecomposeQueryTransform / MultiStepQueryEngine / SubQuestionQueryEngine /
// HyDEQueryTransform (checked in llamaindex 0.12.1), so each technique is written by hand; they are
// small: each is "ask the LLM to rewrite the query, then run the normal retrieve+answer".
import "dotenv/config";
import { Settings } from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";
import { makeLLM } from "../open_source_llms/llms.js";
import { loadRetrievers } from "../hybrid_search/hybrid.js";

// LLM=openai|gemini|together chooses the model used for rewriting AND answering.
export function setup() {
  const name = process.env.LLM ?? "openai";
  Settings.llm = makeLLM(name);
  Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
  return name;
}

// One text-in / text-out LLM call.
export async function ask(prompt) {
  const res = await Settings.llm.chat({ messages: [{ role: "user", content: prompt }] });
  return String(res.message.content).trim();
}

// A "retriever" here is just (text, k) -> [{node, score}].
//   RETRIEVER=vector (default): the saved 512/128 embedding index (needs a working OpenAI key to embed the query)
//   RETRIEVER=bm25            : keyword search from the hybrid-search lesson (no API key needed)
export async function makeRetriever(kind = process.env.RETRIEVER ?? "vector") {
  const { index, bm25 } = await loadRetrievers();
  if (kind === "bm25") return { kind, retrieve: async (text, k) => bm25.retrieve(text, k) };
  if (kind !== "vector") throw new Error(`Unknown RETRIEVER "${kind}" (vector|bm25)`);
  return { kind, retrieve: (text, k) => index.asRetriever({ similarityTopK: k }).retrieve({ query: text }) };
}

const contextOf = (nodes) => nodes.map((n) => n.node.getContent("none")).join("\n\n---\n\n");

// The "default" RAG step: retrieve top-k for `question`, answer only from those chunks.
export async function answerFrom(question, nodes) {
  return ask(
    `Context information is below.\n---------------------\n${contextOf(nodes)}\n---------------------\n` +
      `Given the context information and not prior knowledge, answer the query.\nQuery: ${question}\nAnswer:`,
  );
}
export async function defaultRag(retriever, question, k = 3) {
  const nodes = await retriever.retrieve(question, k);
  return { answer: await answerFrom(question, nodes), nodes };
}

export const titles = (nodes) => nodes.map((n) => n.node.metadata?.title ?? "?");
