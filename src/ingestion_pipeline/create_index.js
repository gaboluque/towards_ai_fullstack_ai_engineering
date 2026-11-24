import { Document, Settings, VectorStoreIndex } from "llamaindex";
import { IngestionPipeline } from "llamaindex/ingestion";
import { SentenceSplitter } from "llamaindex/node-parser";
import { OpenAIEmbedding } from "@llamaindex/openai";
import { ChromaVectorStore } from "@llamaindex/chroma";
import { readCsv } from "../read_csv.js";

// Must be set before creating ChromaVectorStore (its constructor reads it).
const embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
Settings.embedModel = embedModel;

const collectionName = "ingestion_pipeline";

async function buildIndex(vectorStore) {
  const articles = await readCsv("mini-llama-articles.csv");
  const documents = articles.map(
    (article) =>
      new Document({
        text: article.content,
        metadata: {
          title: article.title,
          url: article.url,
          source: article.source,
        },
      }),
  );

  const textSplitter = new SentenceSplitter({
    chunkSize: 1024,
    chunkOverlap: 20,
  });

  // Split each document into nodes, embed them, and store them in Chroma.
  const pipeline = new IngestionPipeline({
    transformations: [textSplitter, embedModel],
    vectorStore,
  });

  const nodes = await pipeline.run({ documents });
  console.log(
    `Ingested ${nodes.length} nodes into Chroma collection "${collectionName}"`,
  );
}

async function getIndex() {
  const forceRebuild = process.env.REBUILD_INDEX === "1";

  let vectorStore = new ChromaVectorStore({ collectionName });

  if (forceRebuild) {
    await vectorStore.client().deleteCollection({ name: collectionName });
    vectorStore = new ChromaVectorStore({ collectionName });
  }

  const collection = await vectorStore.getCollection();
  if ((await collection.count()) > 0) {
    console.log(`Index loaded from Chroma collection "${collectionName}"`);
  } else {
    await buildIndex(vectorStore);
  }

  return VectorStoreIndex.fromVectorStore(vectorStore);
}

const index = await getIndex();

export { getIndex, index };
