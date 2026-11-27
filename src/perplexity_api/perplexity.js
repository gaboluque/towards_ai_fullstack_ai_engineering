// Step 1: ask Perplexity (web-search LLM) 4 questions per tool.
// Perplexity's API is OpenAI-compatible: POST /chat/completions, so plain fetch is enough.
import dotenv from "dotenv";
dotenv.config();

export function createQuestions(tool) {
  return [
    `Describe the developer tool ${tool} in detail. What type of product is it, what types of tasks it is used for? What are the key features and capabilities of the tool? Explain Briefly`,
    `Given the information about ${tool}:
Parent Tools or languages: Give a comma separated list of direct parent software languages or tools it uses. eg for Autokeras this would be; Keras, Python.
Languages it supports: [List the programming languages ${tool} this tool can be imported into, based on official documentation]
Explain Briefly`,
    `What other software tools are used in conjunction with ${tool}. Explain Briefly`,
    `What company built and owns ${tool} Is the product open source? Explain Briefly`,
  ];
}

export async function askPerplexity(question, { model = "sonar", temperature = 0.2 } = {}) {
  const key = process.env.PERPLEXITY_API_KEY;
  if (!key) throw new Error("PERPLEXITY_API_KEY is missing in .env");
  const res = await fetch("https://api.perplexity.ai/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      temperature,
      messages: [
        { role: "system", content: "Be Precise and concise" },
        { role: "user", content: question },
      ],
      // Other options: search_domain_filter (max 3 domains, "-" prefix blacklists),
      // search_recency_filter ("month" | "week" | "day" | "hour")
    }),
  });
  if (!res.ok) throw new Error(`Perplexity ${res.status}: ${await res.text()}`);
  const data = await res.json();
  return { answer: data.choices[0].message.content, usage: data.usage, citations: data.citations ?? [] };
}

export async function researchTool(tool) {
  const out = [];
  for (const question of createQuestions(tool)) {
    out.push({ question, ...(await askPerplexity(question)) });
  }
  return out;
}
