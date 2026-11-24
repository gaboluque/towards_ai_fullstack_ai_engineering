import { Document } from "langchain";
import { OpenAIEmbeddings } from "@langchain/openai";
import { Chroma } from "@langchain/community/vectorstores/chroma";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { readCsv } from "../read_csv.js";

const collectionName = "mini-chunked-dataset";

async function buildIndex() {
  const articles = await readCsv("mini-llama-articles.csv");
  const documents = articles.map((article) => {
    return new Document({
      pageContent: article.content,
      metadata: {
        title: article.title,
        url: article.url,
        source: article.source,
      },
    });
  });

  // Articles exceed the embedding model's 8192-token limit, so split them.
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 100,
  });
  const chunks = await splitter.splitDocuments(documents);

  const embeddings = new OpenAIEmbeddings({ model: "text-embedding-3-small" });

  return Chroma.fromDocuments(chunks, embeddings, {
    collectionName,
  });
}

const chromaDb = await buildIndex();

export { buildIndex, chromaDb };
