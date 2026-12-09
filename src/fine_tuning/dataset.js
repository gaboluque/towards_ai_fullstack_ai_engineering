// Step 1 of fine-tuning: turn question/answer pairs into the chat format OpenAI trains on,
// check the format, and count tokens (tokens = money).
//
// Usage: node src/fine_tuning/dataset.js        (no API key needed; downloads from Hugging Face)
// Output: src/fine_tuning/data/formatted_question_answers_data_{100,30}.jsonl
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { encodingForModel } from "js-tiktoken";

const here = path.dirname(fileURLToPath(import.meta.url));
export const DATA_DIR = path.join(here, "data");
const HF = "https://huggingface.co/datasets/jaiganesan/GPT_4o_mini_Fine_tune/resolve/main";
export const SYSTEM = "As AI Tutor, answer questions related to AI topics in an in-depth and factual manner.";

// Download one jsonl from the public HF dataset (cached on disk).
async function download(name) {
  const file = path.join(DATA_DIR, name);
  try {
    return await fs.readFile(file, "utf8");
  } catch {
    const res = await fetch(`${HF}/${name}`);
    if (!res.ok) throw new Error(`Download failed ${res.status} for ${name}`);
    const text = await res.text();
    await fs.mkdir(DATA_DIR, { recursive: true });
    await fs.writeFile(file, text);
    return text;
  }
}

// {question, answer} -> {messages: [system, user, assistant]}
export const toChat = ({ question, answer }) => ({
  messages: [
    { role: "system", content: SYSTEM },
    { role: "user", content: question },
    { role: "assistant", content: answer },
  ],
});

// Port of the OpenAI cookbook's format check. Returns {errorName: count}; empty = OK.
export function validate(examples) {
  const errors = {};
  const bump = (k) => (errors[k] = (errors[k] ?? 0) + 1);
  const ROLES = ["system", "user", "assistant", "function"];
  const KEYS = ["role", "content", "name", "function_call", "weight"];
  for (const ex of examples) {
    if (typeof ex !== "object" || ex === null || Array.isArray(ex)) { bump("data_type"); continue; }
    const messages = ex.messages;
    if (!messages?.length) { bump("missing_messages_list"); continue; }
    for (const m of messages) {
      if (!("role" in m) || !("content" in m)) bump("message_missing_key");
      if (Object.keys(m).some((k) => !KEYS.includes(k))) bump("message_unrecognized_key");
      if (!ROLES.includes(m.role)) bump("unrecognized_role");
      if ((!m.content && !m.function_call) || typeof m.content !== "string") bump("missing_content");
    }
    if (!messages.some((m) => m.role === "assistant")) bump("example_missing_assistant_message");
  }
  return errors;
}

// Same counting as the course: join each example's message texts, encode, sum.
// (A rough size for budgeting; OpenAI's bill counts a few extra per-message tokens.)
export function countTokens(examples, model = "gpt-4o-mini") {
  let enc;
  try { enc = encodingForModel(model); } catch { enc = encodingForModel("gpt-4o"); }
  return examples.reduce((sum, ex) => sum + enc.encode(ex.messages.map((m) => m.content).join(" ")).length, 0);
}

// Download, format, validate, count, save. Returns {file, examples, tokens}.
export async function prepare(name) {
  const raw = (await download(name)).split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const examples = raw.map(toChat);
  const errors = validate(examples);
  if (Object.keys(errors).length) throw new Error(`Format errors in ${name}: ${JSON.stringify(errors)}`);
  const file = path.join(DATA_DIR, `formatted_${name}`);
  await fs.writeFile(file, examples.map((e) => JSON.stringify(e)).join("\n") + "\n");
  return { file, examples, tokens: countTokens(examples) };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  for (const name of ["question_answers_data_100.jsonl", "question_answers_data_30.jsonl"]) {
    const { file, examples, tokens } = await prepare(name);
    console.log(`${name}: ${examples.length} examples, ${tokens} tokens, no format errors -> ${path.relative(process.cwd(), file)}`);
  }
}
