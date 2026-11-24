import "./setup.js";
import fs from "node:fs";
import { MetadataMode } from "llamaindex";
import { Gemini, GEMINI_MODEL_INFO_MAP } from "@llamaindex/google";
import { loadDocuments, textSplitter, deterministicIds } from "./process_data.js";

const DATASET_PATH = "src/rag_evaluation/rag_eval_dataset.json";

const QA_PROMPT = (context, n) => `Context information is below.

---------------------
${context}
---------------------

Given the context information and not prior knowledge.
generate only questions based on the below query.

You are a Teacher/ Professor. Your task is to setup ${n} questions for an upcoming quiz/examination. 
The questions should be diverse in nature across the document. Restrict the questions to the context information provided.`;

//   queries:       { questionId: questionText }
//   corpus:        { chunkId: chunkText }
//   relevant_docs: { questionId: [chunkId] }   <- the "label": which chunk answers it
export async function generateQuestionContextPairs(nodes, llm, { questionsPerChunk = 1, requestDelayMs = 2000 } = {}) {
  const queries = {};
  const corpus = {};
  const relevant_docs = {};

  for (const [i, node] of nodes.entries()) {
    const text = node.getContent(MetadataMode.NONE);
    corpus[node.id_] = text;

    const { text: raw } = await llm.complete({ prompt: QA_PROMPT(text, questionsPerChunk) });
    const questions = raw
      .trim()
      .split("\n")
      .map((q) => q.replace(/^\d+[\).\s]/, "").trim()) // strip "1. " numbering
      .filter(Boolean)
      .slice(0, questionsPerChunk);

    if (questions.length < questionsPerChunk) {
      console.warn(`Chunk ${i}: only ${questions.length}/${questionsPerChunk} questions generated`);
    }
    for (const question of questions) {
      const questionId = crypto.randomUUID();
      queries[questionId] = question;
      relevant_docs[questionId] = [node.id_];
    }
    console.log(`[${i + 1}/${nodes.length}] ${questions[0]}`);
    await new Promise((r) => setTimeout(r, requestDelayMs)); // be nice to rate limits
  }
  return { queries, corpus, relevant_docs };
}

export function loadDataset() {
  return JSON.parse(fs.readFileSync(DATASET_PATH, "utf-8"));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  if (fs.existsSync(DATASET_PATH) && process.env.REGENERATE !== "1") {
    const d = loadDataset();
    console.log(`Dataset already exists (${Object.keys(d.queries).length} questions). REGENERATE=1 to redo.`);
  } else {
    const model = "gemini-3.8-flash"; // same model id the earlier query engines used
    GEMINI_MODEL_INFO_MAP[model] ??= { contextWindow: 1_000_000 };
    const llm = new Gemini({ apiKey: process.env.GOOGLE_API_KEY, model, temperature: 0.3 });

    // Re-split in memory (deterministic ids => identical to what is stored in Chroma).
    const nodes = await deterministicIds(await textSplitter(await loadDocuments()));
    const limit = Number(process.env.LIMIT ?? 25); // first 25 chunks
    const dataset = await generateQuestionContextPairs(nodes.slice(0, limit), llm);
    fs.writeFileSync(DATASET_PATH, JSON.stringify(dataset, null, 2));
    console.log(`Saved ${Object.keys(dataset.queries).length} questions to ${DATASET_PATH}`);
  }
}
