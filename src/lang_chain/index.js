import dotenv from "dotenv";

dotenv.config();

const { RetrievalQAChain } = await import("@langchain/classic/chains");
const { ChatGoogleGenerativeAI } = await import("@langchain/google-genai");
const { chromaDb } = await import("./create_index.js");

const llm = new ChatGoogleGenerativeAI({
  apiKey: process.env.GOOGLE_AI_API_KEY,
  model: "gemini-3.8-flash",
});

// K = 4 is the # of chinks the retriever returns for each query (Top-K).
// Most similar chunks by embedding similarity.
const retriever = chromaDb.asRetriever(4);

const qa = RetrievalQAChain.fromLLM(llm, retriever, {
  returnSourceDocuments: true,
});

const query = "How many parameters LLaMA2 model has?";
const { text, sourceDocuments } = await qa.invoke({ query });

console.log(text);
console.log(sourceDocuments.map((d) => d.metadata.title));
