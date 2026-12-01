// Build a local vector index over the AI Tutor dataset (762 docs -> ~5.2k chunks of 512 tokens, overlap 128).
// Usage: node src/more_chunks/build_index.js        (index persisted in src/more_chunks/storage)
// Course version also runs LLM extractors (questions, summaries, keywords) per chunk, which
// took ~2 hours there. We skip them: this lesson only changes how many chunks are retrieved.
import "dotenv/config";
import fs from "node:fs";
import { Document, SentenceSplitter, Settings, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";

const DATA = new URL("../ai_tutor_dataset/ai_tutor_knowledge.jsonl", import.meta.url);
export const STORAGE = new URL("./storage", import.meta.url).pathname;

Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });

export function loadDocuments() {
  return fs.readFileSync(DATA, "utf8").trim().split("\n").map((l) => {
    const d = JSON.parse(l);
    return new Document({
      id_: d.doc_id,
      text: d.content,
      metadata: { url: d.url, title: d.name, tokens: d.tokens, source: d.source },
      // Same exclusions as the course: LLM sees url only, embedder sees title only.
      excludedLlmMetadataKeys: ["title", "tokens", "source"],
      excludedEmbedMetadataKeys: ["url", "tokens", "source"],
    });
  });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const docs = loadDocuments();
  console.log(`${docs.length} documents`);
  const storageContext = await storageContextFromDefaults({ persistDir: STORAGE });
  const t = Date.now();
  // Split explicitly: VectorStoreIndex.fromDocuments ignores `transformations` AND Settings.chunkSize
  // in this version (it silently produced ~6.2k default-sized chunks), so we build from nodes.
  const nodes = await new SentenceSplitter({ chunkSize: 512, chunkOverlap: 128 }).getNodesFromDocuments(docs);
  console.log(`${nodes.length} chunks (512/128)`);
  await VectorStoreIndex.init({ nodes, storageContext });
  console.log(`index built and saved to ${STORAGE} in ${((Date.now() - t) / 1000).toFixed(0)}s`);
}
