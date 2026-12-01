// Shared setup for the metadata-filtering lesson: models + Qdrant vector store.
// Qdrant runs in Docker (the JS client has no ":memory:" / on-disk mode like Python's):
//   docker run -d --name towards-ai-qdrant -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
import "dotenv/config";
import { Settings, VectorStoreIndex } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { QdrantVectorStore } from "@llamaindex/qdrant";

export const COLLECTION = "ai_tutor_knowledge_small";
export const QDRANT_URL = process.env.QDRANT_URL ?? "http://localhost:6333";

export function setupModels() {
  Settings.llm = new OpenAI({ model: "gpt-5-mini", temperature: 1, reasoningEffort: "minimal" });
  Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small", embeddingBatchSize: 100 });
}

export function getVectorStore() {
  return new QdrantVectorStore({ url: QDRANT_URL, collectionName: COLLECTION });
}

// Index over an existing collection (no re-embedding), the TS twin of VectorStoreIndex.from_vector_store.
export async function getIndex() {
  return VectorStoreIndex.fromVectorStore(getVectorStore());
}
