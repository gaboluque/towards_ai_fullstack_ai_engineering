# Multimodal LLMs and their role in RAG

Concept lesson, no code. Model names in the course text are dated (GPT-4o, Gemini 2.5,
Claude 3.7, Qwen 2.5-VL); the ideas are what matter. Check current model lists before choosing.

## What "multimodal" means

A **modality** is a type of data: text, image, audio, video. A multimodal LLM takes more than
text as input (and sometimes produces more than text as output).

- Most common today: **image + text in, text out** (these are "visual language models", VLMs).
- Some models also do audio in/out natively (GPT-4o style voice), but it costs more than a
  dedicated speech-to-text + text-to-speech pipeline.
- Open-source lags on the most advanced multimodal features; for image understanding, Qwen-VL
  is a popular open option.
- Trend: instead of bolting a separate image-to-text model onto an LLM, use a model that
  understands images natively.

## How it works (high level)

1. **Encode:** each modality goes through its own encoder (e.g. a Vision Transformer for images).
2. **Tokenise:** the result becomes tokens. An image is cut into small patches, each patch is an
   "image token", the same way text is cut into word pieces.
3. **Attend:** the transformer's attention runs over text tokens and image tokens together, so
   the model relates the words to the picture.
4. **Generate:** it writes the output token by token, conditioned on everything before it.

## Where it helps in a RAG pipeline

| Use                                     | How                                                                                                                                               | Effort                                                 |
|-----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|
| **Better ingestion of messy documents** | Use a multimodal LLM at preprocessing time to describe each PDF page (text, tables, charts, images) as clean text, then index that text as usual. | Low: only the ingestion step changes.                  |
| **Full multimodal RAG**                 | Embed images alongside text, so a text query can retrieve images (and vice versa).                                                                | High: new embeddings, new vector store schema, new UI. |
| **Voice RAG**                           | Speech to text, then normal text retrieval. Later: search directly with audio.                                                                    | Medium.                                                |

**Why the first one matters most.** Text-only extraction often wrecks tables (values land under
the wrong column) and silently drops charts and diagrams. A RAG system built on that text then
answers confidently from the wrong cell. Letting a vision model read the page fixes the data
*before* it enters the index, which is cheaper and safer than changing retrieval.

Examples from the course: an AI tutor (index papers with their figures, return explanations with
matching images, build quizzes), and a cooking assistant (photo of ingredients + dietary
restrictions in text, retrieve recipes).

## Challenges

- **Compute and cost:** images and audio are many tokens; matters for real-time use.
- **Data preparation:** curating and annotating image/audio data is slow.
- **Immature tooling:** image embeddings and vector storage are pricier and less mature than text.
- **Bias and ethics:** visual models can encode stereotypes about race, gender, age.
- **Pipeline changes:** retrieval, storage and UI all need rethinking, not just the model call.

## Optional deep dive: how VLMs are built

All share one shape: **image encoder + connector + language model**.

| Model                  | Image encoder                  | Connector                                                            | Training idea                                                                                        |
|------------------------|--------------------------------|----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| BLIP-2                 | frozen pre-trained             | small trainable Q-Former                                             | train only the connector: cheap, good zero-shot                                                      |
| Flamingo               | frozen vision encoder          | Perceiver Resampler + new cross-attention layers inside a frozen LLM | trained on interleaved web text+images, gets few-shot in-context learning; not released              |
| IDEFICS / OpenFlamingo | open reproductions of Flamingo |                                                                      | open-source options                                                                                  |
| LLaVA                  | CLIP                           | one linear layer (projection matrix W)                               | 2 stages: align on image-caption pairs, then instruction-tune on GPT-4-generated data (158k samples) |

- Training objective: plain **auto-regressive next-token loss** on the text output. Images are
  just extra input tokens.
- **Instruction tuning** (LLaVA, MiniGPT-4, InstructBLIP) is what makes them follow requests
  rather than just caption.
- Beyond vision: PandaGPT (any input via ImageBind), SpeechGPT (speech), NExT-GPT (any to any),
  HuggingGPT (an LLM that routes to other Hugging Face models).

## Takeaways

1. Multimodal = more input types through one model; in practice mostly image+text to text.
2. The best first step in RAG is **multimodal ingestion** (describe pages as text), not a full
   multimodal retrieval system.
3. Text extraction from PDFs fails quietly on tables and charts; that is the problem to solve.
4. Full multimodal RAG is possible but costs more in compute, data prep and engineering.
5. Architecture pattern to remember: encoder, connector, LLM; the connector can be tiny.
