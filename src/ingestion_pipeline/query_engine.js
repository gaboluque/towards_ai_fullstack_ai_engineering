import { Settings, getResponseSynthesizer } from "llamaindex";
import { Gemini, GEMINI_MODEL_INFO_MAP } from "@llamaindex/google";
import { index } from "./create_index.js";

const geminiModel = "gemini-3.8-flash";
GEMINI_MODEL_INFO_MAP[geminiModel] ??= { contextWindow: 1_000_000 };

Settings.llm = new Gemini({
  apiKey: process.env.GOOGLE_AI_API_KEY,
  model: geminiModel,
});

export const queryEngine = index.asQueryEngine({
  // Refine: draft an answer from the first chunk, then refine it with each next chunk.
  // The "no_text" mode can be useful to retrieve the nodes but not synthesize the final response (debugging)
  responseSynthesizer: getResponseSynthesizer("refine"),
  similarityTopK: 3,
});