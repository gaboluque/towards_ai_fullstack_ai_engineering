// Part 1: two ways to get JSON from an LLM.
//  A) prompt-only: ask nicely for JSON, then JSON.parse (works, but nothing guarantees the shape)
//  B) structured outputs: pass a schema; the API enforces it and returns a parsed, typed object
import dotenv from "dotenv";
import OpenAI from "openai";
import { z } from "zod";
import { zodTextFormat } from "openai/helpers/zod";

dotenv.config();
const client = new OpenAI();
const prompt = "Give me the names of the 10 best-selling books, their authors, the year they were published, and a concise summary in JSON format";

// A) earlier approach
const promptOnly = await client.responses.create({
  model: "gpt-5",
  reasoning: { effort: "minimal" },
  instructions: `You output ONLY raw JSON, no backticks or comments. Use the key "Top10BestSellingBooks":
{"Top10BestSellingBooks":[{"title":"..","author":"..","yearPublished":"..","summary":".."}]}`,
  input: prompt,
});
const a = JSON.parse(promptOnly.output_text); // throws if the model added any extra text
console.log("A) prompt-only first book:", a.Top10BestSellingBooks[0]);

// B) schema-enforced (zod plays the role of Pydantic)
const Book = z.object({
  title: z.string().describe("Title of the book"),
  author: z.string().describe("Author of the book"),
  yearPublished: z.number().int().describe("Year the book was published"),
  summary: z.string().describe("Brief summary of the book"),
});
const Books = z.object({ Top10BestSellingBooks: z.array(Book).describe("List of top 10 best-selling books") });

const structured = await client.responses.parse({
  model: "gpt-5",
  reasoning: { effort: "minimal" },
  input: prompt,
  text: { format: zodTextFormat(Books, "books") },
});
console.log("B) structured first book:", structured.output_parsed.Top10BestSellingBooks[0]);
console.log("   yearPublished type:", typeof structured.output_parsed.Top10BestSellingBooks[0].yearPublished);
