// The frozen base embedding model: Gemini gemini-embedding-001 at 768 dimensions, called over the API.
// Like the lesson's OpenAI text-embedding-3-small, we cannot touch its weights, only use its vectors.
// Vectors are L2-normalised (truncated Gemini vectors are not unit length), so dot product = cosine.
// Results are cached on disk by text so reruns do not pay for (or wait on) the same embeddings.
import "dotenv/config";
import crypto from "node:crypto";
import { GoogleGenAI } from "@google/genai";
import { readJson, writeJson, mapLimit } from "./data.js";

export const MODEL = "gemini-embedding-001";
export const DIM = 768;
const ai = new GoogleGenAI({ apiKey: process.env.GOOGLE_API_KEY });
const key = (t) => crypto.createHash("sha1").update(`${MODEL}:${DIM}:${t}`).digest("hex");

export function normalize(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return Float32Array.from(v, (x) => x / n);
}

// texts[] -> Float32Array[] (same order). Batches of 100, 4 batches in flight, retries on errors.
export async function embedAll(texts, label = "embed") {
  const cache = (await readJson("embed_cache.json")) ?? {};
  const todo = [...new Set(texts.filter((t) => !cache[key(t)]))];
  const batches = [];
  for (let i = 0; i < todo.length; i += 100) batches.push(todo.slice(i, i + 100));
  let done = 0;
  await mapLimit(batches, 4, async (batch) => {
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        const r = await ai.models.embedContent({ model: MODEL, contents: batch, config: { outputDimensionality: DIM } });
        r.embeddings.forEach((e, i) => (cache[key(batch[i])] = Array.from(normalize(e.values))));
        break;
      } catch (e) {
        if (attempt === 3) throw e;
        await new Promise((r) => setTimeout(r, 3000 * (attempt + 1)));
      }
    }
    done += batch.length;
    console.log(`  ${label}: ${done}/${todo.length} new texts embedded`);
  });
  if (todo.length) await writeJson("embed_cache.json", cache);
  return texts.map((t) => Float32Array.from(cache[key(t)]));
}
