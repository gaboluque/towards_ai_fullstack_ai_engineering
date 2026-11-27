# Web search API in RAG: agent vs index

Code: `src/web_search/` (`settings.js`, `basic_agent.js`, `tavily.js`, `search_agent.js`,
`search_index.js`, `offline_test.js`).

## Two ways to add live web data

| | 1. Agent + search tool | 2. Search, then index |
|---|---|---|
| Flow | LLM decides to call `search`, reads results, writes the answer | We call search, turn results into `Document`s, build a vector index, query it |
| Code | Very little | A bit more (our usual RAG pipeline) |
| Sources | Hidden unless you dig into the tool-call outputs | Easy: `sourceNodes` give URL, chunk and score |
| Control | Agent picks the query and how many results | You control query, chunking (512/128) and retrieval |
| Best for | Simple questions, quick price checks | Accuracy, citations, news/verification use cases |

## Agents, tools and ReAct

- An **agent** wraps an LLM that can plan and call **tools** (functions): calculator, web search, APIs.
- **ReAct** = Reasoning + Acting: think, pick a tool with arguments, observe the result, repeat
  until it can answer. The written trace makes behaviour easier to debug.
- A tool = **name + description + typed parameters + function**. The model only sees the
  description and schema, so write them clearly.
- ReAct is one agent pattern inside the broader idea of "agentic AI".
- Use a strong model as the agent's brain; planning quality is the bottleneck.

## Tavily

A search API built for LLMs: one call returns ranked results **with the page text already
extracted**, so no scraping library is needed. Free key at app.tavily.com.

## Node mapping

| Course (Python) | Ours |
|---|---|
| `ReActAgent` / `FunctionAgent` | `agent({ tools, llm })` from `@llamaindex/workflow` (tool-calling agent) |
| function with docstring | `tool({ name, description, parameters: z.object(...), execute })` |
| `TavilyToolSpec` | our own `fetch` to `https://api.tavily.com/search` |
| `handler.stream_events()` | `for await (const e of agent.runStream(q))` + `agentStreamEvent.include(e)` |

Our search tool returns each result's **URL with its text**, so even approach 1 can cite sources
if the model is asked to. The course's version does not.

## Status

- **Verified:** the agent calls a tool correctly (`multiply` called with 43 and 45, answered 1935).
  Approach 2's pipeline (index, query, sources) works on canned pages (`offline_test.js`): correct
  Llama 4 sizes, cited the two relevant pages, the unrelated "cooking" page was not retrieved.
- **Not verified:** real Tavily calls. There is no `TAVILY_API_KEY` in `.env`, so `tavily.js`'s
  response shape (`results[].content`, `url`, `title`, `score`) is from memory. Without a key the
  agent got a tool error and said it could not search, which is a graceful failure.

## Data quality

Search engines do not fact-check. Results can be biased, outdated, partial or wrong. Cross-check
facts, prefer reputable sources, and keep URLs so a human can verify. This is another reason to
prefer approach 2 when accuracy matters.

## Takeaways

1. Agent + tool is the fastest way to add live data; search-then-index is the way to get
   traceable, controllable answers.
2. An agent's tool is just a described, typed function; the LLM chooses when to call it.
3. Tavily returns full text, which removes the scraping step.
4. Web content is unverified: always keep sources and cross-check.
