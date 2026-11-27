// Warm-up: an agent with one simple tool. The LLM is bad at arithmetic, so it CALLS the tool.
// Loop (ReAct-style): think -> pick tool + arguments -> run it -> read result -> answer.
import { tool } from "llamaindex";
import { agent, agentStreamEvent, agentToolCallEvent, agentToolCallResultEvent } from "@llamaindex/workflow";
import { z } from "zod";
import { llm } from "./settings.js";

// name + description + typed parameters = what the model sees to decide when/how to call it.
const multiply = tool({
  name: "multiply",
  description: "Multiply two integers and return the result",
  parameters: z.object({ a: z.number(), b: z.number() }),
  execute: ({ a, b }) => String(a * b),
});

const add = tool({
  name: "add",
  description: "Add two integers and return the result",
  parameters: z.object({
    a: z.number(),
    b: z.number(),
  }),
  execute: ({ a, b }) => String(a + b),
})

const multiplyAgent = agent({ tools: [multiply, add], llm });

if (import.meta.url === `file://${process.argv[1]}`) {
  for await (const e of multiplyAgent.runStream("What is the multiplication of 43 and 45?, then add 100?")) {
    if (agentToolCallEvent.include(e)) console.log("*CALL TOOL*", e.data.toolName, JSON.stringify(e.data.toolKwargs));
    if (agentToolCallResultEvent.include(e)) console.log("RESULT", JSON.stringify(e.data.toolOutput.result));
    if (agentStreamEvent.include(e)) process.stdout.write(e.data.delta);
  }
  console.log();
}
