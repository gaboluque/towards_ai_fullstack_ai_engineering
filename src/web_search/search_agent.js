// Approach 1: agent + search tool. The agent decides when to search and writes the final answer.
// Simple, but the answer is not tied to specific sources unless you inspect the tool calls.
// Usage: node src/web_search/search_agent.js "question"
import { agent, agentStreamEvent, agentToolCallEvent, agentToolCallResultEvent } from "@llamaindex/workflow";
import { llm } from "./settings.js";
import { searchTool } from "./tavily.js";

const systemPrompt = `You are a helpful assistant that can search the web for current information.
When you don't have information about recent events or models released after your knowledge cutoff,
use the available search tools to find accurate, up-to-date information.`;

export const searchAgent = agent({ tools: [searchTool], llm, systemPrompt });

if (import.meta.url === `file://${process.argv[1]}`) {
  const q = process.argv[2] || "How many parameters does LLaMA 4 have? List the models with parameters";
  const toolCalls = [];
  for await (const e of searchAgent.runStream(q)) {
    if (agentToolCallEvent.include(e)) console.log("CALL", e.data.toolName, JSON.stringify(e.data.toolKwargs));
    if (agentToolCallResultEvent.include(e)) toolCalls.push(e.data);
    if (agentStreamEvent.include(e)) process.stdout.write(e.data.delta);
  }
  // Sources are only visible by digging into the raw tool outputs:
  console.log("\n\nTool calls made:", toolCalls.length);
}
