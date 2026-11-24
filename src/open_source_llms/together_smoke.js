import dotenv from "dotenv";
import { TogetherLLM } from "@llamaindex/together";
dotenv.config();

const llm = new TogetherLLM({
  model: "openai/gpt-oss-120b",
  apiKey: process.env.TOGETHER_AI_API_TOKEN,
});

const res = await llm.complete({ prompt: "How many parameters does LLaMA 2 have? Answer in one sentence." });
console.log(res.text);
