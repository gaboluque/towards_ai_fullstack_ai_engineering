# Fine-tuning an embedding model (adapter)

## The problem in plain words

An embedding model turns text into numbers so we can search by meaning. Off-the-shelf models are trained on
general text, so they can be weaker on your own domain's wording. Can we **adjust the model using our own
data** so that a question lands closer to the chunk that answers it?

## Overview

1. **Make training data.** We have chunks but no questions. Ask an LLM for 2 quiz questions per chunk. Each
   (question, chunk) pair says "this question should find this chunk".
2. **Keep some data aside.** Split the 762 documents 90/10 into train and validation *before* chunking, so no
   validation chunk shares text with a training chunk.
3. **Train an adapter.** Don't touch the embedding model. Put one small trainable layer on top of its output and
   train only that, so questions move towards their chunk and away from other chunks.
4. **Measure** on the held-out questions: hit rate and MRR, before and after.

## Key takeaways

- **An adapter is a small layer on top of a frozen model.** Cheap to train (no GPU needed), and it works even for
  closed API models whose weights you cannot reach (the lesson does it for OpenAI's `text-embedding-3-small`).
- **Only the query side changes.** Stored document vectors stay as they are, so you do **not** re-embed your
  documents when you retrain the adapter. Only questions pass through the adapter at search time.
- **Contrastive loss** teaches "right chunk close, wrong chunks far". The wrong chunks (negatives) are the
  other chunks in the same training batch.
- **Training data is the real work.** Synthetic questions are a good start, but the model only learns what
  those questions show it. Vague or generic questions teach little.
- **Always measure on data the adapter never saw.** Training loss always goes down; that proves nothing.
- **It may not be worth it.** The lesson itself says: if your domain is close to the model's training data or your
  data is small, the model as-is may do as well. The lesson reports +3 to +10% on retrieval metrics.
- Smaller models gain more from fine-tuning than strong ones.

## The idea in plain words, with an analogy

An embedding model is like a **librarian who files every text on a map**. Texts with similar meaning go to
nearby spots. To search, you put your question on the same map and look at what is nearest. The librarian learned
from general text, so on your own material they sometimes put a question near the wrong chunk. Fine-tuning here
means giving the librarian a **correction rule for questions**, without retraining them.

### Step by step, with an example

1. **We need examples of "this question should find this chunk", and we have none.** Take a chunk, say one about
   deploying BERT on Kubernetes, and ask an LLM for 2 quiz questions it answers, e.g. "How is a BERT model deployed
   with Kubernetes?". That is one pair (question, chunk). Do it for 600 chunks and we get 1,200 pairs.
2. **Hide some data to test honestly.** 10% of the documents are set aside before anything else. The adapter never
   sees them. At the end we check whether it helps on those.
3. **Turn everything into numbers with the frozen model.** Each question and chunk becomes a list of 768 numbers
   (a point on the map). This model is never modified.
4. **The adapter: one small correction applied to questions only.** It is one layer, `new_question = W x question + b`,
   starting as "change nothing" (W is the identity matrix). Training nudges W and b. Chunk points stay fixed, so you
   never re-embed your documents; at search time you run the question through the adapter first.
5. **How it learns: "right chunk close, wrong chunks far".** Take 32 pairs. For question 1, compare it with all 32
   chunks. Only chunk 1 is right; the other 31 are wrong answers. The loss is high if a wrong chunk is closer than
   the right one, and the optimiser adjusts W and b to push the question towards its chunk and away from the others.
   Repeat for several passes (epochs).
6. **Test on the hidden data.** For each hidden question, rank all hidden chunks by closeness. Hit@5: is the right
   chunk in the top 5? MRR: 1 if first, 0.5 if second, and so on.

### What happened, in plain terms

The adapter learned its training pairs well (training loss fell from 0.70 to about 0.2), but on the hidden questions
the hit rate only moved from 75.3% to about 76.8%. That is as small as the random noise in a 612-question test, so
**we cannot claim it helped**. The lesson reports about +3 points. The most likely reason is the questions: some are
too vague to point to one chunk (for example "What is the first numerical value in the sequence?"), no embedding can
fix that, and training on them teaches little.

### The lesson to take away

Fine-tuning an embedding model is cheap to try, but the gain depends on the quality of your question data and on how
weak the base model is on your domain. **Measure on unseen data before you adopt it.** On our data, we would not adopt it.

## What the metrics mean

For each validation question we rank all validation chunks by similarity.
- **Hit rate@5**: share of questions whose source chunk is in the top 5.
- **MRR**: average of 1/rank of the source chunk (1 if first, 0.5 if second, 0 if outside the top 5).

## The code, step by step (`src/embedding_finetune/`)

**1. `data.js`**: loads the 762-entry dataset, shuffles with a fixed seed (same split every run), takes 90% of
documents for training and 10% for validation, and chunks each side (768 tokens, overlap 64, like the lesson).
Gives 2,688 train chunks and 306 validation chunks (the lesson reports 2,732 and 248; random split and chunker differ).

**2. `generate.js`**: for each chunk, one LLM call: "You are a teacher, set 2 quiz questions about this text".
Output is the dataset the lesson calls `TRAIN_DATASET`: `queries`, `corpus` (chunk texts), `relevant_docs`
(which chunk answers which question). Results are cached so you can stop and resume. We used Gemini
(OpenAI key is expired) and a **reduced** run: 600 train chunks (1,200 questions) of 2,688, all 306 validation
chunks (612 questions). It took about 35 minutes.

**3. `embed.js`**: the frozen base model. We use Google's `gemini-embedding-001` at 768 dimensions through the API
(the lesson uses OpenAI's model and a local BAAI model). Vectors are normalised, so dot product = cosine. Cached on disk.

**4. `adapter.js`**: the adapter and its training, written by hand because Node has no PyTorch.
- The adapter is `q' = W·q + b`, with W starting as the identity matrix and b as zeros, so at the start it changes nothing.
- Loss: for question *i* in a batch of 32, score it against all 32 chunks, softmax, and penalise unless chunk *i*
  wins. Temperature 0.05, Adam optimiser.
- The gradients are derived by hand (softmax, then back through the vector normalisation, then the linear layer).

**5. `gradcheck.js`**: because the gradients are hand-written, this compares them with finite differences
(nudge each number, see how the loss moves). Worst relative error 6e-4: they are right.

**6. `evaluate.js`**: hit rate and MRR as described above.

**7. `train.js`**: embeds everything, evaluates the base model, trains the adapter, then evaluates again with the adapter
applied to the **questions only**.

## Results (ours)

Base `gemini-embedding-001`, 612 validation questions over 306 chunks, top 5:

| | hit@5 | MRR |
|---|---|---|
| base (frozen) | 0.753 | 0.600 |
| + adapter, 2 epochs | 0.768 | 0.604 |
| + adapter, 4 epochs (default) | 0.768 | 0.605 |
| + adapter, 8 epochs | 0.760 | 0.607 |
| + adapter, 15 epochs | 0.766 | 0.607 |

(One more setting, 8 epochs with a 3x higher learning rate, gave 0.755 / 0.599. It is in the comment in `train.js`.)

**Honest reading: no clear improvement.** Training loss fell from 0.70 to 0.16-0.31, but validation moved by
0 to 1.5 points of hit@5. With 612 questions the standard error of hit@5 is about 1.7 points, so these gains are
inside the noise. It is one split with no repeats, and I looked at several settings on the same validation set.

The lesson's numbers: OpenAI model 0.935 -> 0.964 hit rate, MRR 0.788 -> 0.821; BAAI bge-small 0.839 -> 0.863,
MRR 0.721 -> 0.750 (about +3 points).

Plausible reasons for ours being smaller (**not tested**):
- Our base model starts from a different place (0.75, with questions that are harder than the lesson's).
- Many generated questions are vague and don't name their chunk, for example "What is the first numerical value recorded at the
  beginning of the provided sequence?". No embedding model can find those, which caps the score.
- We trained on 1,200 pairs, not the lesson's ~5,400.
- A single linear layer has few things to learn when the base model is already strong.

## What was verified, and what was not

Verified: dataset split and chunking, question generation (Gemini), embeddings, the gradient check, training,
and the before/after evaluation above, all run end to end.

Not done:
- **The OpenAI embedding model and the local BAAI bge-small model** from the lesson: OpenAI key is expired, and
  running a local transformer model would need a new dependency. We used Gemini embeddings instead.
- **LlamaIndex's `EmbeddingAdapterFinetuneEngine`**: it does not exist in LlamaIndex.TS, so the adapter and loss
  are our own. The lesson's exact loss and defaults may differ from ours (we use in-batch contrastive loss).
- The full-size run (all 2,688 train chunks), repeated runs, and any significance test.
- Using the adapter inside a real RAG pipeline (querying the saved index through it).

## Gotchas

- Run scripts from the project root (they read `.env` from the working directory).
- The adapter only works with the **same** base model it was trained on, and you must apply it to queries, not documents.
- Generated data and embeddings are cached under `src/embedding_finetune/data/` (git-ignored). Delete it to start fresh.
