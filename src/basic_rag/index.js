import dotenv from "dotenv";

dotenv.config();

const { queryEngine } = await import("./query_engine.js");

export async function query(text) {
  return queryEngine
    .query({ query: text })
    .then((response) => response.message.content);
}

query("How many parameters LLaMA2 model has?").then(console.log);

query("When will Llama 4 be released?").then(console.log);
