// Tavily = search API built for LLMs: one call returns ranked results WITH extracted page text,
// so no separate scraping step is needed (unlike the newspaper-based flow in the earlier lesson).
import dotenv from "dotenv";
import { tool } from "llamaindex";
import { z } from "zod";

dotenv.config();

// Returns [{ url, title, text, score }]
export async function tavilySearch(query, maxResults = 6) {
  const key = process.env.TAVILY_API_KEY;
  if (!key) throw new Error("TAVILY_API_KEY is missing in .env (free key at app.tavily.com)");
  const res = await fetch("https://api.tavily.com/search", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ query, max_results: maxResults }),
  });
  if (!res.ok) throw new Error(`Tavily ${res.status}: ${await res.text()}`);
  const data = await res.json();
  return data.results.map((r) => ({ url: r.url, title: r.title, text: r.content, score: r.score }));
}

// The same search exposed as an agent tool. The output is text; we include the URL of each
// result so the model CAN cite sources (the course's version loses them unless you inspect tool calls).
export const searchTool = tool({
  name: "search",
  description: "Search the web for current information. Returns page excerpts with their URLs.",
  parameters: z.object({
    query: z.string().describe("The search query"),
    max_results: z.number().optional().describe("Number of results, default 6"),
  }),
  execute: async ({ query, max_results }) => {
    const results = await tavilySearch(query, max_results ?? 6);
    return results.map((r) => `URL: ${r.url}\nTitle: ${r.title}\n${r.text}`).join("\n\n---\n\n");
  },
});
