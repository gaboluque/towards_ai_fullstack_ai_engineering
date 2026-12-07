# Query variation and augmentation

## The problem in plain words

RAG finds chunks by comparing the **question** to the **chunks**. That works when the question is simple and
about one thing ("What is PEFT?"). It breaks down when:

- the question is about **several topics at once** ("Write about Llama 3.1, BERT and PEFT"). One search has to
  find chunks for all three, so it finds a blurry mix and misses a topic (our default run found nothing on
  Llama 3.1);
- the question is **short, vague or badly worded**;
- the question **doesn't look like the answer** (a question and its answer rarely share the same words).

Query variation means: **before searching, let an LLM rewrite or split the question.** It is the same idea as
LLM-as-a-judge: an LLM understands the topic better than an embedding model, so use it to help the search.

## Overview

1. Ask the LLM to turn the user's question into something easier to search (sub-questions, or a fake answer).
2. Run the normal retrieve + answer on that.
3. If there were several searches, merge the answers into one final answer.

The four families from the lesson:

| Family | What it does | Example |
|---|---|---|
| **Augmentation** | Split a complex question into simpler ones | "Messi or Maradona?" -> "Who is Messi...", "Who is Maradona...", "Compare them" |
| **Transformation** | Rewrite the question itself (shorter, clearer, or HyDE) | "What were Microsoft's revenues in 2021?" -> "Microsoft revenues 2021" |
| **Expansion** | Add synonyms and related words | "climate change effects" + "global warming impact" |
| **Construction** | Turn the question into a database query: semantic part + structured filters | "movies about aliens in 1980" -> search "aliens" AND year == 1980 (this is the metadata-filtering lesson) |

Question types (why this matters): *factual* vs *argumentative*, and *single-hop* (one fact) vs *multi-hop*
(needs several facts chained). Multi-hop and argumentative questions are the ones that need splitting.

## Key takeaways

- A question about N topics should become N searches. That is the single biggest win we saw.
- **Multi-step** = sequential (each next question depends on previous answers). **Sub-question** = all questions
  written at once and run in parallel. **HyDE** = search with an invented answer instead of the question.
- Every technique costs extra LLM calls (latency + money). Use them for complex questions, not all of them.
- HyDE helps when "an example answer" looks like your data (the course's SQL-folder example). It does **not** help
  when the question has several topics, because one invented passage is still one blurry search.
- LlamaIndex.TS has none of these classes (Python has `StepDecomposeQueryTransform`, `MultiStepQueryEngine`,
  `SubQuestionQueryEngine`, `HyDEQueryTransform`). We wrote them by hand; each is about 20 lines.

## The concepts, step by step

**1. Query types** (they decide whether you need variation)
- *Factual* ("capital of France?") vs *argumentative* ("Messi or Maradona?", needs both sides).
- *Single-hop* needs one fact; *multi-hop* needs several facts chained ("which Netflix series, produced by X,
  had the actress from Y?").
- Simple factual single-hop questions work fine without variation. Multi-hop and argumentative ones are where
  it pays off.

**2. Augmentation: split the question**
- "Messi or Maradona?" becomes "Who is Messi?", "Who is Maradona?", "Compare them". Each is easy to search.
- **Multi-step** is sequential: the LLM sees the question and the Q&A so far, then writes the next
  sub-question. Each step can use what the last one found, which suits multi-hop. Slower (steps run one after
  another).
- **Sub-question** is parallel: one call writes all the sub-questions, they run at the same time, one call
  merges the answers. Faster, but the sub-questions cannot depend on each other's answers.

**3. Transformation: rewrite the question**
- Simple cleanup: "What were Microsoft's revenues in 2021?" becomes "Microsoft revenues 2021".
- **HyDE** (Hypothetical Document Embeddings): the LLM *writes a fake answer* and you search with that. A
  question and its real answer rarely share words, but a fake answer sounds like the real chunks, so its
  embedding lands closer. The fake text may be wrong; that doesn't matter because it is only a search key and
  is never shown to the user.
- It works when an example answer resembles your data (the course's "search my old SQL queries" example). It
  does not fix multi-topic questions: one fake passage is still one blurry search.

**4. Expansion: add related words**
- "climate change effects" is searched together with "global warming impact" and similar phrases. Helps when
  the query is too specific or uses jargon the documents don't.

**5. Construction: turn the question into a database query**
- "Movies about aliens in 1980" is split into a semantic part ("aliens", searched by vector) and a structured
  part (`year == 1980`, an exact filter). Same idea as the metadata-filtering lesson; text-to-SQL is the same
  idea against a database (give the LLM the real schema and a few examples so it doesn't invent tables).

**Cost:** default = 1 LLM call; multi-step = about 2 per step + 1; sub-question = 1 + N + 1; HyDE = 2.
The course's own conclusion: try them on your data, because some techniques only help rare edge cases.

## The code, step by step

Folder `src/query_variation/`.

**`common.js`**: setup and the shared pieces.
- `setup()` picks the LLM with `LLM=openai|gemini|together` (it does the rewriting *and* the answering).
- `ask(prompt)` is one text-in/text-out LLM call.
- `makeRetriever()` returns `retrieve(text, k)`. `RETRIEVER=vector` (default) uses the saved embedding index;
  `RETRIEVER=bm25` uses the keyword search from the hybrid-search lesson (needs no OpenAI key).
- `defaultRag()` is the baseline: retrieve top 3 for the original question, answer from them.

**`multi_step.js`**, a loop:
1. Show the LLM the original question plus the Q&A so far; ask for the *next* sub-question (or `None` if done).
2. Retrieve and answer that sub-question; add the pair to the history.
3. Stop on `None`, a repeated question, or `maxSteps`. Then one call writes the final answer from all pairs.

**`sub_question.js`**:
1. One LLM call returns a JSON list of independent sub-questions (each must name its topic explicitly).
2. Retrieve + answer each, in parallel (`Promise.all`).
3. One call merges the answers.

**`hyde.js`**:
1. The LLM writes a plausible passage that answers the question (it may contain errors; it is only a search key).
2. Search with `question + passage` (the course averages two embeddings; we embed one combined string).
3. Answer from what was retrieved, using the original question.

**`compare.js`**: runs default, multi-step, sub-question and HyDE on the lesson's query and prints the
sub-questions, the retrieved titles and each answer.

Run: `LLM=openai node src/query_variation/compare.js` (add `RETRIEVER=bm25` to avoid the embedding API).

## What was and was not verified

Ran once: `LLM=gemini RETRIEVER=bm25 node src/query_variation/compare.js`, k=3, query "Write about Llama 3.1
Model, BERT and PEFT". Results are in the comment at the bottom of `compare.js`:

- default found no Llama 3.1 chunks and said so;
- multi-step made 3 per-topic sub-questions, and the Llama 3.1 step retrieved the Llama 3.1 articles;
- sub-question made 6 sub-questions and gave the most complete answer (at twice the retrievals);
- HyDE's passage covered all three topics, retrieval stayed mixed, and the answer again lacked Llama 3.1.

Not verified:
- **The vector (embedding) retriever**, which is what the course uses and what HyDE is designed for: the OpenAI
  key is expired. With a new key run `node src/query_variation/compare.js`.
- It is **one query, one run, one LLM**: anecdotal, not a measurement. Gemini was used because the OpenAI LLM is
  also unavailable; the course used gpt-5-mini and gemini-2.5-flash and we did not reproduce its outputs.
- Query *expansion* and *construction* are explained but have no new code (construction = the metadata
  filtering lesson; expansion in the course relies on a knowledge-graph retriever we don't have).
