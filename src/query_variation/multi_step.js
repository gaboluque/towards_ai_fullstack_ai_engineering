// Multi-step query rewriting (the course's StepDecomposeQueryTransform + MultiStepQueryEngine).
// Loop: the LLM sees the ORIGINAL question + the Q&A found so far and proposes the NEXT sub-question.
// We answer it with plain RAG, add the pair to the history, and repeat until the LLM says it is done
// (or maxSteps). Finally one call writes the answer from all Q&A pairs.
import { ask, answerFrom } from "./common.js";

const nextPrompt = (question, history, indexSummary) =>
  `The original question is: ${question}
The data source is described as: ${indexSummary}
Given the previous reasoning below, write the next sub-question that must be answered to fully answer the original question.
Rules: ask about ONE thing only; never repeat a previous sub-question; if the previous Q&A already cover everything, reply exactly: None
Previous reasoning:
${history.length ? history.map((h, i) => `Q${i + 1}: ${h.q}\nA${i + 1}: ${h.a}`).join("\n") : "(none yet)"}
Next sub-question:`;

export async function multiStep(retriever, question, { k = 3, maxSteps = 3, indexSummary = "RAG, machine learning, deep learning and generative AI articles" } = {}) {
  const history = [];
  for (let i = 0; i < maxSteps; i++) {
    const q = (await ask(nextPrompt(question, history, indexSummary))).replace(/^["']|["']$/g, "");
    if (/^none\b/i.test(q) || history.some((h) => h.q.toLowerCase() === q.toLowerCase())) break; // done, or repeating itself
    const nodes = await retriever.retrieve(q, k);
    history.push({ q, a: await answerFrom(q, nodes), nodes });
  }
  const notes = history.map((h) => `Q: ${h.q}\nA: ${h.a}`).join("\n\n");
  const answer = await ask(`Use only the notes below to answer the question.\nNotes:\n${notes}\n\nQuestion: ${question}\nAnswer:`);
  return { answer, steps: history };
}
