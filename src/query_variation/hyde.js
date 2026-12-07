// HyDE (Hypothetical Document Embeddings): ask the LLM to WRITE a plausible answer, then search with
// that text instead of (or next to) the question. An answer "sounds like" the real chunks more than a
// question does, so its embedding lands closer to them. The invented text may contain errors; it is
// only a search key and is never shown as the answer.
import { ask, answerFrom } from "./common.js";

export const hypotheticalDoc = (question) =>
  ask(`Write a passage, as it might appear in a technical article or documentation, that answers the question below. Be specific; use the technical terms an expert would.\nQuestion: ${question}\nPassage:`);

// includeOriginal mirrors the course's include_original=True. The course averages the two embeddings;
// here we embed ONE string (question + passage), which is simpler and behaves similarly.
export async function hyde(retriever, question, { k = 3, includeOriginal = true } = {}) {
  const doc = await hypotheticalDoc(question);
  const nodes = await retriever.retrieve(includeOriginal ? `${question}\n\n${doc}` : doc, k);
  return { answer: await answerFrom(question, nodes), nodes, doc };
}
