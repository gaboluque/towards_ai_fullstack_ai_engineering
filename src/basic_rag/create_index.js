import fs from "node:fs/promises";
import path from "node:path";
import {
  Document,
  Settings,
  VectorStoreIndex,
  storageContextFromDefaults,
} from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";
import { SentenceSplitter } from "llamaindex/node-parser";
import { readCsv } from "../read_csv.js";

const persistDir = path.resolve("storage");
const docStorePath = path.join(persistDir, "doc_store.json");
const indexStorePath = path.join(persistDir, "index_store.json");
const vectorStorePath = path.join(persistDir, "vector_store.json");

const cacheMarkerPaths = [indexStorePath, vectorStorePath];

Settings.embedModel = new OpenAIEmbedding({
  model: "text-embedding-3-small",
});
// Split the text into sentences - chunks the text into smaller pieces
Settings.nodeParser = new SentenceSplitter();

async function indexCacheExists() {
  try {
    await Promise.all(cacheMarkerPaths.map((filePath) => fs.access(filePath)));
    return true;
  } catch {
    return false;
  }
}

async function persistIndex(index) {
  await fs.mkdir(persistDir, { recursive: true });

  const { docStore, indexStore, vectorStores } = index.storageContext;
  await docStore.persist(docStorePath);
  await indexStore.persist(indexStorePath);
  for (const vectorStore of Object.values(vectorStores)) {
    if (typeof vectorStore.persist === "function") {
      await vectorStore.persist(vectorStorePath);
    }
  }
}

async function buildIndex() {
  const articles = await readCsv("mini-llama-articles.csv");
  const documents = articles.map((article) => {
    return new Document({
      text: article.content,
      metadata: {
        title: article.title,
        url: article.url,
        source: article.source,
      },
    });
  });

  const storageContext = await storageContextFromDefaults({});

  const index = await VectorStoreIndex.fromDocuments(documents, {
    storageContext,
    logProgress: true,
  });

  await persistIndex(index);
  console.log(`Index built and persisted under ${persistDir}`);

  return index;
}

async function loadIndex() {
  const storageContext = await storageContextFromDefaults({
    persistDir,
  });

  const index = await VectorStoreIndex.init({ storageContext });
  console.log(`Index loaded from ${persistDir}`);

  return index;
}

async function getIndex() {
  const forceRebuild = process.env.REBUILD_INDEX === "1";

  if (!forceRebuild && (await indexCacheExists())) {
    return loadIndex();
  }

  return buildIndex();
}

const index = await getIndex();

export { getIndex, index, persistDir };
