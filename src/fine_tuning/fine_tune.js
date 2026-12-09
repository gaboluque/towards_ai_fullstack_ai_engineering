// Step 2: start an OpenAI fine-tuning job from the formatted files (the lesson does this in the web UI;
// this is the "by code" route the lesson's notebook mentions).
//
// THIS COSTS MONEY (about $0.30 to $0.60 for this dataset), so it only runs with --run.
// Usage:
//   node src/fine_tuning/fine_tune.js                 # dry run: shows what would be sent
//   node src/fine_tuning/fine_tune.js --run           # upload files, create job, wait for it
//   EPOCHS=3 BATCH=4 LR=0.8 node src/fine_tuning/fine_tune.js --run   # the lesson's best settings
//   node src/fine_tuning/fine_tune.js --status ftjob-xxxx             # check a job later
import "dotenv/config";
import fs from "node:fs";
import OpenAI from "openai";
import { prepare } from "./dataset.js";
import { trainingCost } from "./costs.js";

const BASE = "gpt-4o-mini-2024-07-18";
const hyper = {
  n_epochs: Number(process.env.EPOCHS ?? 3),
  batch_size: Number(process.env.BATCH ?? 4),
  learning_rate_multiplier: Number(process.env.LR ?? 0.8),
};
const client = () => new OpenAI({ apiKey: process.env.OPENAI_API_KEY?.trim() });

async function report(openai, id) {
  const job = await openai.fineTuning.jobs.retrieve(id);
  console.log(`status: ${job.status}  fine_tuned_model: ${job.fine_tuned_model ?? "(not yet)"}`);
  if (job.status === "failed") console.log(job.error);
  const events = await openai.fineTuning.jobs.listEvents(id, { limit: 20 });
  for (const e of [...events.data].reverse()) console.log(`  ${e.message}`);
  return job;
}

const args = process.argv.slice(2);
if (args[0] === "--status") {
  await report(client(), args[1]);
} else {
  const train = await prepare("question_answers_data_100.jsonl");
  const val = await prepare("question_answers_data_30.jsonl");
  console.log(`train ${train.examples.length} ex / ${train.tokens} tokens, validation ${val.examples.length} ex`);
  console.log(`base model ${BASE}, hyperparameters ${JSON.stringify(hyper)}`);
  console.log(`estimated training cost: $${trainingCost(train.tokens, hyper.n_epochs).toFixed(2)}`);

  if (!args.includes("--run")) {
    console.log("\nDry run. Add --run to upload the files and start the job.");
  } else {
    const openai = client();
    const upload = (f) => openai.files.create({ file: fs.createReadStream(f), purpose: "fine-tune" });
    const [tf, vf] = [await upload(train.file), await upload(val.file)];
    const job = await openai.fineTuning.jobs.create({
      model: BASE,
      training_file: tf.id,
      validation_file: vf.id,
      suffix: "ai-tutor",
      hyperparameters: hyper,
    });
    console.log(`created ${job.id}; polling every 30s (Ctrl+C is safe, use --status ${job.id} later)`);
    for (;;) {
      await new Promise((r) => setTimeout(r, 30_000));
      const j = await report(openai, job.id);
      if (["succeeded", "failed", "cancelled"].includes(j.status)) break;
    }
  }
}
