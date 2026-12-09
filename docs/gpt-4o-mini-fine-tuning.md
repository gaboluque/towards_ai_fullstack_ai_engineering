# Fine-tuning GPT-4o-mini for the AI Tutor

## The problem in plain words

The AI Tutor answers a lot of questions with RAG. A big model (GPT-4o) writes good answers but is
expensive. A small model (GPT-4o-mini) is about 17x cheaper but writes shallower answers.
Can we **teach the small model to answer like the big one**, so we get the quality at the small price?

## Overview

1. **Show the gap.** Same question, same retrieved chunks, two generators. Only the LLM changes.
   GPT-4o gives a fuller, more nuanced answer; mini is correct but thinner.
2. **Do the cost maths** (below) to see whether fine-tuning is even worth it.
3. **Build a training set** of 100 question/answer pairs, where the answers were written by GPT-4o
   ("distillation": the big model is the teacher). Plus 30 pairs kept aside to measure on unseen data.
4. **Fine-tune** `gpt-4o-mini-2024-07-18` on it (OpenAI web UI, or by code).
5. **Compare again**: tuned mini vs mini vs GPT-4o on the same question.

## Key takeaways

- Fine-tuning here teaches **style and depth**, not new facts. The facts still come from retrieval (RAG).
  So RAG and fine-tuning are combined, not alternatives.
- The upfront cost is tiny next to the running cost. The lesson's example: about $1.10 once
  (data ~$0.50 + training ~$0.60), against about $1,320 a month saved at 10,000 questions a day.
- **But the saving depends on traffic.** At low volume the bill is small anyway and fine-tuning may not pay off.
- Estimate before you run. Training cost = tokens in the file x epochs x price.
- Read the loss curves. Training loss going down while validation loss goes up means **overfitting**
  (memorising the 100 examples). Fix with hyperparameters, more and more varied data.
- The lesson's best settings: **3 epochs, batch size 4, learning rate multiplier 0.8**. A bigger batch
  (1 -> 4) made the curves smoother and the train/validation gap smaller.
- The big risk: a training set that is not representative of real user questions. The model then
  learns those pairs, not the skill. Knowing your users matters more than any setting.
- It is an experiment. Results are judged by reading answers and loss curves, so measure before you commit.

## The cost argument, step by step

Prices from the lesson (September 2024, per 1M tokens). They change, so check before relying on them.

| Model | Input | Output |
|---|---|---|
| gpt-4o | $2.50 | $10.00 |
| gpt-4o-mini | $0.15 | $0.60 |
| fine-tuned gpt-4o-mini (to use it) | $0.30 | $1.20 |
| training gpt-4o-mini | $3.00 per 1M training tokens | |

10,000 questions a day x 2,000 prompt tokens = 20M input tokens a day:

- gpt-4o: $50 a day, **$1,500 a month**
- fine-tuned mini: $6 a day, **$180 a month**
- saving: **$1,320 a month**

Two details the lesson glosses over, both visible when you run `costs.js`:

- A fine-tuned model costs **double the base mini** per token ($0.30 vs $0.15). The lesson's $6 a day
  uses the fine-tuned price, which is right. Plain mini would be $3 a day.
- The "$0.60 training cost" matches about **4 epochs** of the 50,425-token file. At the 3 epochs the
  lesson ends up using it is about $0.45, at 2 epochs $0.30.
- Output tokens are ignored in the lesson's maths. They matter for long answers.

## The code, step by step

All in `src/fine_tuning/`.

**1. `dataset.js`: prepare the data** (needs no API key).
- Downloads `question_answers_data_100.jsonl` and `_30.jsonl` from the public Hugging Face dataset.
- Each `{question, answer}` becomes the chat format OpenAI trains on:
  `{messages: [system, user, assistant]}`. The system line is "As AI Tutor, answer questions related to AI
  topics in an in-depth and factual manner." The user message is the question, the assistant message is
  the GPT-4o answer, i.e. the behaviour we want to copy.
- `validate()` is a port of the OpenAI cookbook check (every message has a role and string content, there is
  an assistant message, and so on). Bad data fails the job after you waited, so check first.
- `countTokens()` uses `js-tiktoken`. Result: **50,425** and **14,811** tokens, exactly the lesson's numbers.
- Writes `data/formatted_*.jsonl` (git-ignored).

**2. `costs.js`: the money maths** above as a script. Pass your own traffic:
`node src/fine_tuning/costs.js 2000 1500`.

**3. `fine_tune.js`: start the job by code.** The lesson uses the web UI; the notebook also shows the code route.
- Uploads the two files (`purpose: "fine-tune"`), then `fineTuning.jobs.create` with the base model,
  `suffix: "ai-tutor"` (so you can recognise the result), and the hyperparameters.
- Polls the job and prints events. The result is a model name like `ft:gpt-4o-mini-2024-07-18:org:ai-tutor:xxxx`.
- **It only spends money with `--run`.** Without it, it is a dry run showing files, settings and estimated cost.

**4. `compare.js`: the side-by-side.** Same retrieval (top 5 chunks), three LLMs: `gpt-4o`, `gpt-4o-mini`,
and your tuned model via `FT_MODEL=...`. Only the generator changes, so any difference in the answers is the model.

## What the lesson's own comparison shows

With the same question and the same source chunks, all three answers are correct and cover the same
ideas. GPT-4o is more complete about what happens when the knowledge source is removed; mini is shorter
and more generic; the tuned mini is structured, in-depth and close to GPT-4o in tone. The lesson's own
write-up admits that for simple questions mini and 4o look alike. The gap only shows on complex questions.
Note this judgement is a human reading of one question, not a measured score.

## What was verified here, and what was not

Verified (no API key needed):
- Dataset download, formatting, validation and token counts (50,425 and 14,811, matching the lesson).
- Cost maths ($50 / $1,500 / $6 / $180 / $1,320 reproduce).
- The dry run of `fine_tune.js`.

**Not run**: the real fine-tuning job, the model comparison, and any loss curve. My OpenAI key is expired
(401), and a job also needs a paid account. `fine_tune.js` and `compare.js` are written against the
OpenAI SDK but have **never been executed**, so treat them as untested until you run them. Also:
`compare.js` uses our saved 512/128 index, not the course's Chroma store, so its retrieved chunks differ
from the lesson's, and answers will too.

## Gotchas

- Fine-tuning access depends on your OpenAI account, and the base model name must be the dated one
  (`gpt-4o-mini-2024-07-18`).
- Model names and prices move. The lesson's tuned model id is its own; yours will be different.
- Overfitting is easy with 100 examples. Keep the validation file for **unseen** questions, and look at the gap.
