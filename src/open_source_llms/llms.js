import { OpenAI } from "@llamaindex/openai";
import { TogetherLLM } from "@llamaindex/together";
import { Gemini, GEMINI_MODEL_INFO_MAP } from "@llamaindex/google";

// One place that knows how to build each candidate generator.
// Pick one with the LLM env var: together | openai | gemini
const GEMINI_MODEL = "gemini-3.8-flash";
GEMINI_MODEL_INFO_MAP[GEMINI_MODEL] ??= { contextWindow: 1_000_000 };

export const LLM_FACTORIES = {
  // Open-weight model served by Together AI (Llama 4 Scout is no longer serverless).
  together: () =>
    new TogetherLLM({
      model: "openai/gpt-oss-120b",
      apiKey: process.env.TOGETHER_AI_API_TOKEN?.trim(),
    }),
  openai: () => new OpenAI({ model: "gpt-5-mini", reasoningEffort: "minimal", temperature: 1 }),
  gemini: () => new Gemini({ apiKey: process.env.GOOGLE_API_KEY, model: GEMINI_MODEL, temperature: 0.1 }),
};

export function makeLLM(name) {
  const make = LLM_FACTORIES[name];
  if (!make) throw new Error(`Unknown LLM "${name}". Use: ${Object.keys(LLM_FACTORIES).join(", ")}`);
  return make();
}
