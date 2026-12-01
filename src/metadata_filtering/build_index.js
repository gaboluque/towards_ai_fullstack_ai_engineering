// Build a Qdrant collection whose chunks carry LLM-extracted keywords as metadata.
// Usage: node src/metadata_filtering/build_index.js        (needs Qdrant: see common.js)
//
// Course: all 762 docs -> 1,181 chunks, ~9 min of keyword LLM calls. We use a ~65-doc subset
// (all the tai_blog posts that mention BERT or PEFT, plus a few from other sources) so the demo
// runs in a couple of minutes. Pipeline: Document -> SentenceSplitter 512/128 -> KeywordExtractor
// (10 keywords/chunk, gpt-5-mini) -> embeddings -> Qdrant.
import fs from "node:fs";
import { Document, SentenceSplitter, Settings, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { KeywordExtractor } from "llamaindex/extractors";
import { QdrantClient } from "@qdrant/js-client-rest";
import { setupModels, getVectorStore, COLLECTION, QDRANT_URL } from "./common.js";

const DATA = new URL("../ai_tutor_dataset/ai_tutor_knowledge.jsonl", import.meta.url);

function loadSubset() {
  const rows = fs.readFileSync(DATA, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const small = rows.filter((r) => r.tokens <= 6000);
  const has = (re) => (r) => re.test(r.content);
  const pick = new Map();
  const add = (list) => list.forEach((r) => pick.set(r.doc_id, r));
  add(small.filter((r) => r.source === "tai_blog").filter(has(/\bBERT\b/)).slice(0, 8));
  add(small.filter((r) => r.source === "tai_blog").filter(has(/\bPEFT\b/)).slice(0, 8));
  // Other sources, so the "source" filter has something to exclude.
  for (const s of ["peft", "transformers", "llama_index", "langchain", "trl", "openai_cookbooks"]) {
    add(small.filter((r) => r.source === s).slice(0, 6));
  }
  add(small.filter((r) => r.source === "tai_blog").slice(0, 10));
  return [...pick.values()];
}

// Same metadata + exclusions as the previous lessons (course's create_docs_from_list).
const toDocument = (d) =>
  new Document({
    id_: d.doc_id,
    text: d.content,
    metadata: { url: d.url, title: d.name, tokens: d.tokens, source: d.source },
    excludedLlmMetadataKeys: ["title", "tokens", "source"],
    excludedEmbedMetadataKeys: ["url", "tokens", "source"],
  });

if (import.meta.url === `file://${process.argv[1]}`) {
  setupModels();
  const docs = loadSubset().map(toDocument);
  console.log(`${docs.length} documents`);

  // Fresh collection each run.
  await new QdrantClient({ url: QDRANT_URL }).deleteCollection(COLLECTION).catch(() => {});

  const nodes = await new SentenceSplitter({ chunkSize: 512, chunkOverlap: 128 }).getNodesFromDocuments(docs);
  console.log(`${nodes.length} chunks`);

  // Keyword extraction: one LLM call per chunk, 8 at a time.
  const extractor = new KeywordExtractor({ llm: Settings.llm, keywords: 10 });
  const t = Date.now();
  let done = 0, next = 0;
  await Promise.all(Array.from({ length: 8 }, async () => {
    while (next < nodes.length) {
      const n = nodes[next++];
      const out = await extractor.extractKeywordsFromNodes(n);
      // The TS extractor names the key `excerptKeywords`; the course (Python) uses `excerpt_keywords`.
      if (out.excerptKeywords) n.metadata.excerpt_keywords = out.excerptKeywords;
      if (++done % 50 === 0) console.log(`  keywords ${done}/${nodes.length}`);
    }
  }));
  console.log(`keywords done in ${((Date.now() - t) / 1000).toFixed(0)}s`);
  console.log(nodes[0].metadata);

  const storageContext = await storageContextFromDefaults({ vectorStore: getVectorStore() });
  await VectorStoreIndex.init({ nodes, storageContext }); // embeds + upserts into Qdrant
  console.log(`stored in Qdrant collection "${COLLECTION}"`);
}
