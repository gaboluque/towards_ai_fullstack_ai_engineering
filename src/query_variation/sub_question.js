// Sub-question query engine (the course's SubQuestionQueryEngine).
// Different from multi-step: ONE call writes ALL sub-questions up front (so they don't depend on each
// other's answers), they are answered IN PARALLEL, and a synthesizer merges the answers.
import { ask, answerFrom } from "./common.js";

export async function generateSubQuestions(question) {
  const text = await ask(
    `Break the question into the smallest set of independent sub-questions (max 6) that, answered separately, would cover it.
Each must make sense on its own (name the topic explicitly; no "it" / "they").
Reply with ONLY a JSON array of strings.
Question: ${question}`,
  );
  const json = text.match(/\[[\s\S]*\]/)?.[0];
  const list = json ? JSON.parse(json) : [];
  return list.length ? list : [question]; // fall back to the original question
}

export async function subQuestion(retriever, question, { k = 3 } = {}) {
  const subs = await generateSubQuestions(question);
  const steps = await Promise.all(
    subs.map(async (q) => {
      const nodes = await retriever.retrieve(q, k);
      return { q, a: await answerFrom(q, nodes), nodes };
    }),
  );
  const notes = steps.map((s) => `Q: ${s.q}\nA: ${s.a}`).join("\n\n");
  const answer = await ask(`Use only the notes below to write a single answer to the question.\nNotes:\n${notes}\n\nQuestion: ${question}\nAnswer:`);
  return { answer, steps };
}
