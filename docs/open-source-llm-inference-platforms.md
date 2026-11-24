# Open-source LLMs via inference platforms (and when to rent a dedicated GPU)

Code: `src/open_source_llms/`. Prices checked 2026-11-24 against Together's API
(`/v1/models`, `/v1/hardware?model=...`).

## Why use an open model through an API instead of self-hosting

- **Cheaper per token:** the provider didn't pay to train the model (Meta, OpenAI, etc. released the weights).
- **Better hardware utilisation:** many customers share the same GPUs (batching), so cost per token drops.
- **Optimised serving:** custom kernels, quantisation, sometimes custom chips (Groq LPU).
- **Extras:** fine-tuning, private-cloud options on the same platform.
- **Catch:** the same model name can be served with different quantisation on different providers.
  Same name does not mean same quality. Benchmark the provider, not just the model.

Platforms: Together AI, Groq (speed, custom LPU), Fireworks AI, Replicate.

## What we found building it in Node

| Course | Our run |
|---|---|
| `llama-index-llms-together` | `@llamaindex/together` (`TogetherLLM`, a thin subclass of the OpenAI client) |
| Llama 4 Scout on serverless | **Not serverless any more.** `400 Unable to access non-serverless model`. Every Meta Llama model we probed gave the same error. |
| (stand-in) | `openai/gpt-oss-120b`, $0.15 in / $0.60 out per 1M tokens, similar to Scout's $0.18 / $0.59 |

Lesson: a provider can drop a model from its serverless tier. The `/models` listing still showed
Scout with a price, so a listing is not proof you can call it. Keep the model name in one place
(`llms.js`) so swapping is a one-line change, and have an evaluation harness to check the
replacement.

Install note: `npm install @llamaindex/together --legacy-peer-deps` (an unrelated `zod` peer clash
with the LangChain packages).

## Results (20 questions, top-4, gpt-5 judge)

| Generator | Faithfulness | Relevancy | Latency (50-states prompt) |
|---|---|---|---|
| gpt-oss-120b (Together) | 0.95 | 1.00 | 2.12 s |
| gpt-5-mini (OpenAI) | 1.00 | 1.00 | 2.56 s |
| gemini-3.8-flash (Google) | 1.00 | 1.00 | 6.55 s |

Quality is indistinguishable on this easy, single-chunk dataset (one miss in 20 is noise), so the
choice rests on cost, latency, privacy and vendor independence. Details and caveats are in the
comments at the bottom of `evaluate_response.js` and `speed_test.js`.

## Serverless vs dedicated endpoint

- **Serverless:** pay per token. Nothing when idle. Shared hardware.
- **Dedicated:** pay per GPU-minute **whenever it is running**, used or not. Choose hardware,
  replica count, autoscaling and batch size. Can serve fine-tuned or custom models.

### Break-even: which one is cheaper?

- **Serverless is like a taxi.** You pay per ride (per token) and nothing when idle.
  For `gpt-oss-120b`: $0.15 per 1M input tokens, $0.60 per 1M output tokens.
- **Dedicated is like renting a car by the hour.** You pay while you hold it, used or not.
  One H100: $0.0915 per minute, about $132 a day if always on.

Renting only beats taxis if you drive a lot. The **break-even** is the volume where both cost the same.

**The calculation** (everything in dollars per minute):

1. Dedicated costs a fixed **$0.0915/min**.
2. Serverless costs `tokens × price per token`. The price depends on your input/output mix.
   RAG is input-heavy (you paste chunks into every prompt, the answer is short), so assume
   90% input / 10% output:

   ```
   blended price = 0.9 × $0.15 + 0.1 × $0.60 = $0.195 per 1M tokens
   ```

3. Break-even is where the two costs match:

   ```
   $0.0915/min = tokens_per_minute × ($0.195 / 1,000,000)
   tokens_per_minute = 0.0915 / 0.195 × 1,000,000 ≈ 469,000
   ```

- **Below ~469k tokens/min:** serverless is cheaper (you'd pay for an idle GPU).
- **Above ~469k tokens/min:** dedicated is cheaper (its price doesn't grow with usage).

**Why the mix matters.** Output tokens cost 4x input tokens, so an output-heavy workload has a
bigger serverless bill and dedicated wins sooner:

| Token mix                   | Blended $/1M | Break-even, 1×H100 ($0.0915/min) | 2×H100 ($0.183/min) |
|-----------------------------|--------------|----------------------------------|---------------------|
| 100% output                 | 0.600        | ~152k tokens/min                 | ~305k               |
| 50 / 50                     | 0.375        | ~244k                            | ~488k               |
| **90% input (typical RAG)** | **0.195**    | **~469k**                        | **~938k**           |
| 100% input                  | 0.150        | ~610k                            | ~1.22M              |

**What 469k tokens/min means in practice.** One RAG query is about 2,000 tokens (4 chunks of 512
plus prompt and answer). So 469k tokens/min is about **235 queries a minute, or 4 every second,
nonstop all day**. Prototypes and small apps rarely get there, which is the lesson's point:
dedicated endpoints are for high, steady traffic.

### The break-even is price only: a rented GPU has a ceiling

The calculation above assumes one GPU can serve whatever volume you plug in. It can't. One H100
only processes so many tokens per second, and beyond that requests queue up (latency climbs) or
fail. That ceiling depends on:

- **Model and precision:** a 120B model on one GPU is slower than a small one; quantisation changes it.
- **Prompt and answer length:** RAG prompts are long (~2k tokens) and cost more compute.
- **Batch size:** more concurrent requests batched together means more total throughput, but
  each request is slower.
- **Latency target:** if answers must be fast, you can't pack the GPU full.

When one GPU isn't enough you add more, and cost moves in steps:

| Hardware | $/min |
|---|---|
| 1×H100 | 0.0915 |
| 2×H100 | 0.183 |
| 4×H100 | 0.366 |

We did **not** measure the real throughput of `gpt-oss-120b` on one H100, so we don't know whether
~469k tokens/min is within its ceiling. Treat the break-even as the point *below which dedicated
is never worth it*, not proof that it works above it. The full check has three steps:

1. **Price check (above):** below the break-even, stay serverless.
2. **Capacity check:** load-test to find how many requests per second one GPU holds at your
   latency target. That tells you how many GPUs you need.
3. **Real break-even:** compare the cost of that many GPUs against serverless at your volume.
   If one GPU only holds half the break-even volume, you need two, and the break-even doubles.

Serverless doesn't have this problem. The provider spreads load over a large shared pool, so the
limit you hit is a rate limit, not a hardware ceiling.

**Other things the calculation leaves out:**

- **Spiky traffic.** Break-even assumes steady load. Busy at noon, idle at night? You still pay
  for the night.
- **Non-cost reasons** to go dedicated: data isolation, guaranteed capacity (no rate limits),
  your own fine-tuned weights, predictable latency.

### A note on the course's number

The lesson computes `0.26 / 0.88 × 1M = 295k tokens/min`. The `0.88` does not follow from the
prices it quotes (Scout: $0.18 in + $0.59 out = $0.77 if you simply add them; a blended price
would be lower still), so we could not reproduce 295k from the stated inputs. The method is
right; use the table above, with your own input/output mix and the live GPU price, rather than
that figure. The September GPU price has also changed: 2×H100 was $0.26/min, now $0.183/min.

## Takeaways

1. An open model behind an API gives the open-weight model without owning GPUs.
2. Pin and test the model you depend on; serverless availability changes.
3. Quality parity on an easy dataset says little. Use correctness and harder questions before
   switching generators.
4. Dedicated endpoints pay off only at high, steady volume. Compute the break-even with your real
   token mix, then load-test: the break-even is price only, and a GPU has a throughput ceiling.
