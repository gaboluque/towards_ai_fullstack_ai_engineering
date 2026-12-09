# Fine-tuning 101

Concept-only lesson (no code yet; the next lesson fine-tunes a model for the AI Tutor).

## The problem in plain words

A pre-trained LLM knows language in general. For *your* task it can still be sloppy: wrong format, wrong tone,
too slow, too expensive. Prompting and RAG change what the model is **told** or **shown**. Fine-tuning changes the
model itself: you train it a bit more on your examples, so its **weights** change. Prompting and RAG give it
better inputs; fine-tuning makes it a better model for your job.

## Overview

1. Collect examples of the input and the output you want (hundreds to thousands, good quality).
2. Train a pre-trained model a bit more on them (SFT: supervised fine-tuning).
3. Use the tuned model instead of the original. It now behaves the way the examples showed, without instructions.

The lesson's picture: a user pastes a messy property listing, the assistant answers with clean JSON. After tuning on
many such pairs the model gives the right JSON with **no instructions and no examples in the prompt**.

## Key takeaways

- Fine-tuning changes **how** the model answers (format, tone, procedure), not **what it knows**. It is a poor way
  to add new facts, and it can't handle fast-changing data. Use RAG for knowledge.
- Good uses: fixed formats (JSON, SQL), a style or tone, a step-by-step method set by experts, and **cost/latency**:
  a small tuned model can match a big one on one task and be cheaper and faster.
- It is rarely the first step. It needs lots of good data. Try prompts, better data and RAG first; fine-tune when you
  need more accuracy or want to cut cost in production.
- Full fine-tuning updates all weights (billions): expensive and can overfit on small data. **LoRA** and **QLoRA** train
  a small add-on instead (see below), so a consumer GPU is enough.
- The three tools are complementary, not rivals: prompting first, RAG for knowledge, fine-tuning for behaviour.
- Ethics: tuning on biased data amplifies the bias; sensitive training data raises ownership and privacy issues.

## The concepts, step by step

**1. What fine-tuning is.** Resume training of a pre-trained model on a small task-specific set. The weights change.
It keeps its general language ability and gets better at your task.

**2. Techniques, split in two questions.**
- *How does it learn from data?* **Instruction fine-tuning** teaches the model to treat prompts as instructions (most
  chat models already had this). **SFT** trains on (prompt, ideal answer) pairs. **RLHF** (and DPO, RLAIF) trains from
  human (or AI) preferences about which answer is better.
- *Which weights change?* **Full fine-tuning**: all of them (flexible, costly, overfit risk). **Adapter layers**: add
  small trainable layers, freeze the rest. **LoRA**: freeze the original weights and train two small matrices whose
  product is added to a weight matrix (usually in attention layers). Far fewer trainable parameters, less GPU memory,
  and the original knowledge is preserved, which avoids "catastrophic forgetting". **QLoRA**: LoRA on a model stored
  in 4-bit numbers (quantization; NF4 type, double quantization, paged optimizers). The paper fine-tunes a 65B model on
  one 48 GB GPU at 16-bit quality. Tools: Hugging Face PEFT, Lit-GPT, BitsAndBytes.

**3. Where to fine-tune.** From no-code to full control: OpenAI (GPT-3.5/4/4o/4o-mini, UI or API), Google AI Studio
and Vertex AI (Gemini; AI Studio had small limits: 40k chars in, 5k out, input-output pairs only, no JSON mode, as of
Oct 2024), Azure AI Studio, Amazon SageMaker, Hugging Face AutoTrain, LlamaIndex (wrappers around those endpoints),
or your own/rented GPU.

**4. Prompting vs prompt tuning vs RAG vs fine-tuning.**
- *Prompting* (few-shot, chain of thought): quickest, cheapest, try it first.
- *Prompt tuning*: learn a few special input tokens/embeddings that steer the model; weights stay frozen. A bridge
  between prompting and fine-tuning.
- *RAG*: add outside, up-to-date knowledge. More moving parts (vector DB, retrieval quality, keeping data fresh).
- *Fine-tuning*: change behaviour and style; needs a labelled dataset; weak for new or changing facts.

**5. Combining them.** The grid in the lesson: **prompt engineering** (clear instructions, tests, longer context) and
**RAG** (hybrid search, reranking, query augmentation, BM25, Graph RAG, caching) optimize the *context*; **fine-tuning**
(LLM, embedding model, distillation) optimizes the *model*. "All of the above" = model routers (classify the question,
send it to the right tuned model), using RAG answers as fine-tuning examples, and using the tuned model's results in your
evaluation. A curated dataset sits under all of it, and a custom UI that lets users spot mistakes surrounds it.

## What was and was not verified

Nothing was run: this lesson has no code. The notes follow the lesson text; the Gemini limits and model names are the
course's, dated October 2024, and age quickly.
