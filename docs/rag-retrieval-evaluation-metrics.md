# RAG Retrieval Evaluation Metrics

These five metrics grade the **retrieval step** of a RAG pipeline: did the retriever bring back the right chunks, and in a good order? They do not grade the LLM's final answer.

```
User question → Retriever → [Prompt Question + Sources Found] → LLM → Response
                               ▲
                               └── these metrics evaluate this step
```

## What you need

A labeled evaluation set: questions paired with the chunk(s) that **should** be retrieved (the "ground truth"). For each question, run the retriever with a fixed top-k (for example k = 3) and compare the retrieved chunks to the ground truth.

## 1. Precision

**Of the chunks I retrieved, how many were relevant?**

```
precision = relevant retrieved / total retrieved
```

Example: retrieve 3 chunks, 1 is correct, so precision = 1/3.

Low precision means noise. Irrelevant chunks go into the prompt, which costs tokens and can distract the LLM.

## 2. Recall

**Of all the relevant chunks that exist, how many did I retrieve?**

```
recall = relevant retrieved / total relevant
```

Example: 2 chunks hold the answer, you retrieved 1 of them, so recall = 1/2.

Low recall means the LLM never sees information it needs.

Precision and recall pull against each other: raising top-k tends to raise recall and lower precision.

## 3. Hit rate

**For what fraction of questions did at least one correct chunk appear in the top-k?**

It is a yes/no per question, averaged over the whole set. With 10 questions where 8 had a correct chunk somewhere in the results, hit rate = 0.8.

It is the simplest and most forgiving metric. It ignores the position of the hit and how many hits there were.

## 4. Mean Reciprocal Rank (MRR)

**How high up is the first correct chunk?**

For each question, take `1 / rank of the first relevant result`, then average over all questions.

| Rank of first relevant chunk | Reciprocal rank |
|------------------------------|-----------------|
| 1                            | 1.00            |
| 2                            | 0.50            |
| 3                            | 0.33            |
| not found                    | 0               |

It matters because LLMs weigh early context more heavily, and some setups only use the top result. A hit at rank 1 is much better than a hit at rank 5.

## 5. Normalized Discounted Cumulative Gain (NDCG)

**How good is the whole ranking, with relevant chunks near the top rewarded more?**

- **Gain:** each result gets a relevance score, either binary (relevant or not) or graded (for example 0 to 3).
- **Discounted:** the score is divided by a factor that grows with position, so a relevant chunk at rank 1 counts for more than the same chunk at rank 5.
- **Cumulative:** the discounted scores are summed over the top-k (this is DCG).
- **Normalized:** DCG is divided by the best possible DCG (the ideal ordering), giving a value between 0 and 1.

An NDCG of 1.0 means a perfect ranking. Unlike MRR, it accounts for all relevant results and not just the first, and it supports graded relevance.

## Comparison

| Metric    | Question it answers                    | Cares about order?   |
|-----------|----------------------------------------|----------------------|
| Precision | How much of what I got is useful?      | No                   |
| Recall    | How much of what's useful did I get?   | No                   |
| Hit rate  | Did I get at least something useful?   | No                   |
| MRR       | How early was the first useful result? | Yes (first hit only) |
| NDCG      | How good is the overall ranking?       | Yes (all hits)       |
