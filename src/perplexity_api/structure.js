// Step 2: turn the free-text Perplexity answers into a validated object with OpenAI structured outputs.
// Zod schema = the Pydantic model of the course. The model is forced to return JSON matching it.
import dotenv from "dotenv";
import OpenAI from "openai";
import { z } from "zod";
import { zodResponseFormat } from "openai/helpers/zod";

dotenv.config();
const client = new OpenAI();

export const ToolInformation = z.object({
  description: z.string().describe("Give a 4 sentence description of the tool in one full paragraph."),
  parent: z.string().describe("Give a comma separated list of direct parent software tools it uses / is dependent on."),
  languages: z.array(z.string()).describe("Compatible software languages."),
  mapping: z.array(z.string()).describe("Alternative spellings of this tool. Include acronyms (or full words if the acronym was given for the tool name)"),
  category: z.array(z.string()).describe("Types of task the product is used for. Use only 1-3 word category names, not full sentences."),
  related_tools: z.array(z.string()).describe("Other tools it is compatible with."),
  company: z.string().describe("What company or organisation owns/builds the tool?"),
});

const SYSTEM_PROMPT = `You have researched a specific AI developer tool which could be a tool, platform, library, framework, language or model (among others). You will output information about this in the requested format.

Further instructions:
Don't use over the top or dramatic language like groundbreaking, mindblowing etc.
Don't use strong terms like "amazing", "intriguing", "fascinating", "must-read", or "outstanding".
Do NOT use these words: "embarking", "delve", "vibrant", "realm", "endeavour" or "dive into".

Fields should only be filled if the information is available in the following context. Otherwise, leave the field empty.
Here are the source materials from your research to use:
`;

export async function structure(context, model = "gpt-5") {
  const res = await client.chat.completions.parse({
    model,
    reasoning_effort: "minimal", // structuring is easy; skip expensive reasoning
    messages: [{ role: "user", content: SYSTEM_PROMPT + context }],
    response_format: zodResponseFormat(ToolInformation, "tool_information"),
  });
  const msg = res.choices[0].message;
  if (!msg.parsed) throw new Error(`Could not parse: ${msg.refusal ?? msg.content}`);
  return { info: msg.parsed, usage: res.usage };
}
