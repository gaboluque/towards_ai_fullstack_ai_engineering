import {
  Document,
  Settings,
  storageContextFromDefaults,
  VectorStoreIndex,
} from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";
import { SentenceSplitter } from "llamaindex/node-parser";
import { readCsv } from "../read_csv.js";
import { ChromaVectorStore } from "@llamaindex/chroma";

// Must be set before creating ChromaVectorStore (its constructor reads it).
Settings.embedModel = new OpenAIEmbedding({
  model: "text-embedding-3-small",
});
Settings.nodeParser = new SentenceSplitter();

const collectionName = "chroma";

async function buildIndex(vectorStore) {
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

  const storageContext = await storageContextFromDefaults({ vectorStore });
  const index = await VectorStoreIndex.fromDocuments(documents, {
    storageContext,
    logProgress: true,
  });
  console.log(`Index built in Chroma collection "${collectionName}"`);
  return index;
}

async function getIndex() {
  const forceRebuild = process.env.REBUILD_INDEX === "1";

  let vectorStore = new ChromaVectorStore({ collectionName });

  if (forceRebuild) {
    await vectorStore.client().deleteCollection({ name: collectionName });
    // Recreate the store so it gets a fresh, empty collection.
    vectorStore = new ChromaVectorStore({ collectionName });
  }

  const collection = await vectorStore.getCollection();
  if ((await collection.count()) > 0) {
    console.log(`Index loaded from Chroma collection "${collectionName}"`);
    return VectorStoreIndex.fromVectorStore(vectorStore);
  }

  return buildIndex(vectorStore);
}

const index = await getIndex();

export { getIndex, index };
