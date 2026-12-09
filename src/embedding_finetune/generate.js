// Step 1: make a training set when you have none. For each chunk, ask an LLM for 2 quiz questions that the
// chunk answers. Each (question, chunk) pair is one training example. (LlamaIndex: generate_qa_embedding_pairs.)
//
// Usage: [TRAIN=800] [VAL=248] node src/embedding_finetune/generate.js
//   TRAIN / VAL = how many chunks to use for each side (the course uses all: ~2732 and ~248).
// Uses Gemini (the OpenAI key is expired). Resumable: finished chunks are cached in data/qa_cache.json.
import { makeLLM } from "../open_source_llms/llms.js";
import { loadNodes, textOf, readJson, writeJson, mapLimit, shuffle } from "./data.js";

// The prompt LlamaIndex uses by default.
const prompt = (context, n) =>
  `Context information is below.\n\n---------------------\n${context}\n---------------------\n\n` +
  `Given the context information and not prior knowledge.\ngenerate only questions based on the below query.\n\n` +
  `You are a Teacher/ Professor. Your task is to setup ${n} questions for an upcoming quiz/examination. ` +
  `The questions should be diverse in nature across the document. Restrict the questions to the context information provided.` +
  `\nOutput one question per line, with no numbering and no other text.`;

const clean = (s) => s.replace(/^\s*(?:\d+[.)]|[-*•])\s*/, "").trim();

async function makeDataset(nodes, llm, cache, label) {
  const queries = {}, corpus = {}, relevant_docs = {};
  let done = 0;
  await mapLimit(nodes, 16, async (node) => {
    const id = node.id_;
    corpus[id] = textOf(node);
    if (!cache[id]) {
      for (let attempt = 0; attempt < 3 && !cache[id]; attempt++) {
        try {
          const res = await llm.chat({ messages: [{ role: "user", content: prompt(corpus[id], 2) }] });
          const qs = String(res.message.content).split("\n").map(clean).filter((q) => q.length > 10).slice(0, 2);
          if (qs.length) cache[id] = qs;
        } catch (e) { await new Promise((r) => setTimeout(r, 2000 * (attempt + 1))); }
      }
    }
    (cache[id] ?? []).forEach((q, i) => { const qid = `${id}#${i}`; queries[qid] = q; relevant_docs[qid] = [id]; });
    if (++done % 50 === 0) { console.log(`  ${label}: ${done}/${nodes.length}`); await writeJson("qa_cache.json", cache); }
  });
  await writeJson("qa_cache.json", cache);
  return { queries, corpus, relevant_docs };
}

const { trainNodes, valNodes } = await loadNodes();
console.log(`chunks available: train ${trainNodes.length}, validation ${valNodes.length}`);
const nTrain = Number(process.env.TRAIN ?? 800), nVal = Number(process.env.VAL ?? valNodes.length);
const llm = makeLLM("gemini");
const cache = (await readJson("qa_cache.json")) ?? {};

const train = await makeDataset(shuffle(trainNodes, 7).slice(0, nTrain), llm, cache, "train");
const val = await makeDataset(valNodes.slice(0, nVal), llm, cache, "val");
await writeJson("train_dataset.json", train);
await writeJson("val_dataset.json", val);
console.log(`train: ${Object.keys(train.corpus).length} chunks, ${Object.keys(train.queries).length} questions`);
console.log(`val:   ${Object.keys(val.corpus).length} chunks, ${Object.keys(val.queries).length} questions`);
const sample = Object.entries(val.queries)[0];
console.log(`example: "${sample[1]}"`);
