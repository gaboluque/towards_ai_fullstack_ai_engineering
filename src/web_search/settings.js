import dotenv from "dotenv";
import { Settings } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";

dotenv.config();

// gpt-5 family only accepts temperature 1; minimal reasoning keeps tool-calling agents fast/cheap.
export const llm = new OpenAI({ model: "gpt-5-mini", temperature: 1, reasoningEffort: "minimal" });
Settings.llm = llm;
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
