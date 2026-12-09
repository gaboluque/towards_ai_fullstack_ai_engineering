// Step 2 + 3: embed the data with the frozen base model, train the adapter, compare before/after on the
// held-out validation questions.
//
// Usage: [EPOCHS=4] [LR=0.0003] [BATCH=32] node src/embedding_finetune/train.js
// Needs data/train_dataset.json and data/val_dataset.json (run generate.js first) and GOOGLE_API_KEY.
import fs from "node:fs/promises";
import path from "node:path";
import { DATA_DIR, readJson } from "./data.js";
import { embedAll } from "./embed.js";
import { LinearAdapter, train } from "./adapter.js";
import { evaluate } from "./evaluate.js";

const EPOCHS = Number(process.env.EPOCHS ?? 4);
const LR = Number(process.env.LR ?? 3e-4);
const BATCH = Number(process.env.BATCH ?? 32);

const trainSet = await readJson("train_dataset.json");
const valSet = await readJson("val_dataset.json");
if (!trainSet || !valSet) throw new Error("Run generate.js first.");

// 1. Embed everything with the frozen base model.
const tqIds = Object.keys(trainSet.queries), tcIds = Object.keys(trainSet.corpus);
const vqIds = Object.keys(valSet.queries), vcIds = Object.keys(valSet.corpus);
const embQ = (ds, ids) => embedAll(ids.map((i) => ds.queries[i]), "queries");
const embC = (ds, ids) => embedAll(ids.map((i) => ds.corpus[i]), "chunks");
const [tqV, tcV, vqV, vcV] = [await embQ(trainSet, tqIds), await embC(trainSet, tcIds), await embQ(valSet, vqIds), await embC(valSet, vcIds)];
const tcByID = Object.fromEntries(tcIds.map((id, i) => [id, tcV[i]]));
const vqByID = Object.fromEntries(vqIds.map((id, i) => [id, vqV[i]]));

// 2. Training pairs: (question vector, its chunk vector).
const pairs = tqIds.map((qid, i) => ({ q: tqV[i], d: tcByID[trainSet.relevant_docs[qid][0]] }));
console.log(`train pairs: ${pairs.length}, validation questions: ${vqIds.length} over ${vcIds.length} chunks`);

// 3. Evaluate BEFORE (base model only).
const before = evaluate(valSet, vqByID, vcIds, vcV);

// 4. Train the adapter.
const adapter = new LinearAdapter(tqV[0].length);
train(adapter, pairs, { epochs: EPOCHS, batchSize: BATCH, lr: LR, log: (ep, loss) => console.log(`  epoch ${ep}: train loss ${loss.toFixed(4)}`) });

// 5. Evaluate AFTER: adapt the QUERY vectors only; the chunk vectors stay as they were.
const adapted = Object.fromEntries(vqIds.map((id) => [id, adapter.forward(vqByID[id])]));
const after = evaluate(valSet, adapted, vcIds, vcV);

const row = (n, r) => `${n.padEnd(22)} hit@5 ${r.hitRate.toFixed(4)}   MRR ${r.mrr.toFixed(4)}   (${r.n} questions)`;
console.log("\n" + row("base (frozen)", before));
console.log(row("base + adapter", after));
await fs.mkdir(DATA_DIR, { recursive: true });
await fs.writeFile(path.join(DATA_DIR, "adapter.json"), JSON.stringify(adapter.toJSON()));

// RESULTS (our run: 600 train chunks -> 1200 questions; 306 validation chunks -> 612 questions;
// base = gemini-embedding-001 @768 dims; questions written by Gemini; hit@5 / MRR@5):
//   base (frozen)                          0.7533 / 0.5999
//   adapter  2 epochs lr 3e-4 (train loss 0.45)  0.7680 / 0.6038
//   adapter  4 epochs lr 3e-4 (train loss 0.31)  0.7680 / 0.6048   <- default
//   adapter  8 epochs lr 3e-4 (train loss 0.22)  0.7598 / 0.6069
//   adapter  8 epochs lr 1e-3 (train loss 0.14)  0.7549 / 0.5991
//   adapter 15 epochs lr 3e-4 (train loss 0.16)  0.7663 / 0.6072
// Train loss falls a lot, validation barely moves (+0 to +1.5 points hit@5). With 612 questions the standard
// error of hit@5 is about 1.7 points, so this is NOT a clear improvement. The course saw +3 points (0.93 -> 0.96).
// Single split, no repeats; the settings were looked at on the validation set itself.
