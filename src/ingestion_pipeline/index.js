import dotenv from "dotenv";

dotenv.config();

const { queryEngine } = await import("./query_engine.js");

export async function query(text) {
  return queryEngine
    .query({ query: text })
    .then((response) => {
      response.sourceNodes.forEach(sourceNode => {
        console.log({
          id: sourceNode.node.id_,
          title: sourceNode.node.metadata.title,
          content: sourceNode.node.text
        });
      })

      return response.message.content;
    });
}

query("How many parameters LLaMA2 model has?").then(console.log);

query("When will Llama 4 be released?").then(console.log);
