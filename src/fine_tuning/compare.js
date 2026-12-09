// Step 3: the lesson's comparison. Same question, same retrieved chunks, three generators:
//   gpt-4o, gpt-4o-mini, and your fine-tuned gpt-4o-mini. Only the LLM changes.
//
// Usage: FT_MODEL=ft:gpt-4o-mini-2024-07-18:org:ai-tutor:xxxx node src/fine_tuning/compare.js ["question"]
// Needs a WORKING OPENAI_API_KEY (embedding the query, plus the three models). Not run here: the key is expired.
// Uses our saved 512/128 index (the course uses a Chroma store downloaded from Hugging Face).
import "dotenv/config";
import { Settings } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { loadSavedIndex } from "../rag_tuning/common.js";

const QUESTION =
  process.argv[2] ??
  "Compare the knowledge retention abilities of a RAG model versus a BERT-based model that has been extensively fine-tuned using PEFT techniques. How do their outputs differ when the knowledge source is removed?";

Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
const index = await loadSavedIndex();

const models = { "gpt-4o": "gpt-4o", "gpt-4o-mini": "gpt-4o-mini" };
if (process.env.FT_MODEL) models["fine-tuned"] = process.env.FT_MODEL;
else console.log("(set FT_MODEL to include your fine-tuned model)\n");

for (const [label, model] of Object.entries(models)) {
  const llm = new OpenAI({ model, temperature: 1 });
  const engine = index.asQueryEngine({ llm, similarityTopK: 5 });
  const res = await engine.query({ query: QUESTION });
  console.log(`===== ${label} =====\n${res.message.content}\n`);
}
