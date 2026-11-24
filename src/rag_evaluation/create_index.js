import { VectorStoreIndex } from "llamaindex";
import { IngestionPipeline } from "llamaindex/ingestion";
import { ChromaVectorStore } from "@llamaindex/chroma";
import { embedModel } from "./setup.js";
import { loadDocuments, textSplitter, deterministicIds } from "./process_data.js";

const collectionName = "mini-llama-articles";

async function buildIndex(vectorStore) {
  const documents = await loadDocuments();
  const pipeline = new IngestionPipeline({
    // Order matters: split -> assign deterministic ids -> embed. The vector store saves
    // whatever id the node has at the end, so ids must be final before embedding/storing.
    transformations: [textSplitter, deterministicIds, embedModel],
    vectorStore,
  });
  const nodes = await pipeline.run({ documents });
  console.log(`Ingested ${nodes.length} chunks into "${collectionName}"`);
  return nodes;
}

export async function getIndex() {
  let vectorStore = new ChromaVectorStore({ collectionName });
  if (process.env.REBUILD_INDEX === "1") {
    // Course uses create_collection (errors if it exists); here we reset explicitly.
    await vectorStore.client().deleteCollection({ name: collectionName }).catch(() => {});
    vectorStore = new ChromaVectorStore({ collectionName });
  }
  const collection = await vectorStore.getCollection();
  if ((await collection.count()) > 0) {
    console.log(`Index loaded from Chroma collection "${collectionName}"`);
  } else {
    await buildIndex(vectorStore);
  }
  return { index: await VectorStoreIndex.fromVectorStore(vectorStore), vectorStore };
}

// Run directly: `node src/rag_evaluation/create_index.js`
if (import.meta.url === `file://${process.argv[1]}`) {
  const { vectorStore } = await getIndex();
  const collection = await vectorStore.getCollection();
  const sample = await collection.get({ limit: 3, include: ["metadatas"] });
  console.log("count:", await collection.count());
  console.log("sample ids:", sample.ids.map((id) => id.slice(0, 12) + "..."));
}
