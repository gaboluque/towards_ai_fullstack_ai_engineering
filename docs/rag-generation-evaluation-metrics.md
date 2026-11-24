# RAG Generation Evaluation Metrics

These three metrics grade the **generation step** of a RAG pipeline: the LLM's response, given the question and the retrieved sources. For the retrieval side, see [rag-retrieval-evaluation-metrics.md](./rag-retrieval-evaluation-metrics.md).

```
Question ──┐
           ├──► LLM ──► Response   ← these metrics evaluate this
Sources ───┘
```

| Metric             | Compares the response to | Question it answers                     |
|--------------------|--------------------------|-----------------------------------------|
| Faithfulness       | the retrieved sources    | Is the answer supported by the context? |
| Answer relevancy   | the question             | Does the answer address what was asked? |
| Answer correctness | a ground-truth answer    | Is the answer actually right?           |

> **Textbook vs. LlamaIndex.** The sections below give the general definitions (e.g. Ragas-style). LlamaIndex's evaluators implement them a bit differently; see [How LlamaIndex implements them](#how-llamaindex-implements-them).

## 1. Faithfulness (groundedness)

**Does every claim in the answer come from the retrieved context, or did the model make things up?**

It detects hallucination. Typically an LLM judge splits the answer into individual claims and checks each one against the sources:

```
faithfulness = supported claims / total claims
```

Example: the context says Llama 2 has 7B, 13B and 70B models. The answer says "Llama 2 has 7B, 13B and 70B models, and was trained on 5 trillion tokens". The second claim is not in the context, so faithfulness = 1/2. The answer could be true in the real world and still score badly, because the metric only asks whether the *context* supports it.

Needs no ground-truth answer: just the question, the retrieved sources and the response.

## 2. Answer relevancy

**Does the answer actually address the question?**

It catches responses that are accurate but off-topic, evasive or padded. Example: asked "How many parameters does Llama 2 have?", an answer that explains Llama 2's licensing is faithful but irrelevant.

A common implementation has an LLM generate the questions the answer would be a good response to, then measures how similar those are to the original question. An LLM judge can also rate it directly. Also needs no ground truth.

Note: "I don't know, the context doesn't say" is faithful but scores low on textbook answer relevancy, even though it is the right behavior when retrieval failed (like the Llama 4 query in this project). LlamaIndex's `RelevancyEvaluator` may judge it differently because it compares against the retrieved context.

## 3. Answer correctness

**Does the answer match the true answer?**

This compares the response to a reference answer you wrote, so it is the only one of the three that needs ground truth. It usually combines:

- **Factual overlap:** are the key facts present and not contradicted?
- **Semantic similarity:** do the two answers mean the same thing?

An LLM judge often does the scoring. It is the closest thing to "was the end result right", but also the most expensive, because someone has to write the reference answers.

## How LlamaIndex implements them

Checked against the prompts in the installed `llamaindex@0.12.1` (`llamaindex/evaluation`). The names match the textbook metrics, but the mechanics differ:

| | Textbook | LlamaIndex |
|---|---|---|
| **Faithfulness** | Split the answer into claims; score = supported / total | One YES/NO per answer: "is this information supported by the context?" Judge answers YES if *any* context supports it, even if most of the context is unrelated. Large contexts are processed in batches and the verdict is refined (once YES, it stays YES). Scored as pass/fail, so the reported number is the share of questions that passed. |
| **Relevancy** | Response vs. question only (answer relevancy) | `RelevancyEvaluator` judges the **query and response together against the retrieved context**: "is the response for the query in line with the context information?" It therefore also reflects whether retrieval returned on-topic chunks, not just whether the answer addresses the question. One YES/NO per question. |
| **Correctness** | LLM-judged match to a reference | `CorrectnessEvaluator`: needs `query`, `response` and `reference`; returns a 1-5 `score` plus written `feedback`. |

Consequences:
- Faithfulness here is lenient and coarse: one unsupported claim in an otherwise grounded answer may still pass, and the judge only needs *some* chunk to support the answer.
- A relevancy pass does not prove the answer is on-topic by itself; the judge also sees the chunks. High relevancy with low faithfulness (e.g. our top_6 run: 1.00 vs 0.75) means the answer fit the topic and context but included claims the chunks don't back up.
- Neither pass/fail metric checks truth. Only correctness uses a reference answer.

## Reading the scores together

The pattern of scores shows where the pipeline is failing:

| Retrieval | Faithfulness | Relevancy | Correctness | Likely problem                                                    |
|-----------|--------------|-----------|-------------|-------------------------------------------------------------------|
| Good      | Low          | any       | Low         | LLM hallucinating or ignoring the context (prompt or model issue) |
| Good      | High         | Low       | Low         | LLM answers a different question (prompt issue)                   |
| Poor      | High         | any       | Low         | Model is honestly using bad context (fix retrieval)               |
| Good      | High         | High      | Low         | Reference answer or chunking issue worth inspecting               |

A bad final answer can come from either retrieval or generation, and these metrics tell you which to fix.
