// The adapter: ONE linear layer applied to the QUERY embedding only.
//     query' = W * query + b          (W starts as the identity matrix, b as zeros)
// Document embeddings are never changed, so the stored index does not need re-embedding. That is the
// lesson's point: "we can retrain the adapter on different data without re-embedding all the documents".
// The base model stays frozen (here it is an API model; we could not change it anyway).
//
// Training = nudge W and b so that each question lands closer to ITS chunk than to the other chunks.
// Loss = contrastive (InfoNCE) with in-batch negatives: inside a batch, chunk i is the right answer for
// question i and every other chunk in the batch is a wrong answer. Written by hand (no PyTorch in Node):
// the gradients are short enough to derive, see train() below.
import { normalize } from "./embed.js";

export class LinearAdapter {
  constructor(dim) {
    this.dim = dim;
    this.W = new Float32Array(dim * dim); // row-major, W[r*dim + c]
    for (let i = 0; i < dim; i++) this.W[i * dim + i] = 1; // identity: at the start the adapter changes nothing
    this.b = new Float32Array(dim);
  }

  // q' = W q + b (not normalised)
  forwardRaw(q) {
    const { dim, W, b } = this;
    const out = new Float32Array(dim);
    for (let r = 0; r < dim; r++) {
      let s = b[r];
      const row = r * dim;
      for (let c = 0; c < dim; c++) s += W[row + c] * q[c];
      out[r] = s;
    }
    return out;
  }

  forward(q) { return normalize(this.forwardRaw(q)); }

  toJSON() { return { dim: this.dim, W: Array.from(this.W), b: Array.from(this.b) }; }
  static fromJSON(o) { const a = new LinearAdapter(o.dim); a.W = Float32Array.from(o.W); a.b = Float32Array.from(o.b); return a; }
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// Loss and gradient of one batch (analytic, derived by hand). Split out so gradcheck.js can test it.
export function batchGradient(adapter, batch, temperature) {
  const { dim } = adapter;
  const B = batch.length;
  let total = 0;
  const raws = batch.map((p) => adapter.forwardRaw(p.q));
  const norms = raws.map((r) => Math.sqrt(dot(r, r)) || 1);
  const us = raws.map((r, i) => r.map((x) => x / norms[i])); // unit-length adapted queries

  const gW = new Float32Array(dim * dim), gb = new Float32Array(dim);
  for (let i = 0; i < B; i++) {
    // scores of question i against every chunk in the batch, softmax -> p
    const sc = batch.map((p) => dot(us[i], p.d) / temperature);
    const mx = Math.max(...sc);
    const ex = sc.map((x) => Math.exp(x - mx));
    const Z = ex.reduce((a, b) => a + b, 0);
    const p = ex.map((x) => x / Z);
    total += -Math.log(p[i] + 1e-12);

    // dL/du_i = (1/B)(1/temperature) * sum_j (p_j - [j==i]) d_j
    const gu = new Float32Array(dim);
    for (let j = 0; j < B; j++) {
      const w = (p[j] - (j === i ? 1 : 0)) / (B * temperature);
      const d = batch[j].d;
      for (let k = 0; k < dim; k++) gu[k] += w * d[k];
    }
    // through the normalisation: dL/dq'_i = (gu - (gu . u_i) u_i) / |q'_i|
    const proj = dot(gu, us[i]);
    const gq = new Float32Array(dim);
    for (let k = 0; k < dim; k++) gq[k] = (gu[k] - proj * us[i][k]) / norms[i];
    // q' = W q + b  =>  dW += gq q^T, db += gq
    const q = batch[i].q;
    for (let r = 0; r < dim; r++) {
      const g = gq[r];
      gb[r] += g;
      const row = r * dim;
      for (let c = 0; c < dim; c++) gW[row + c] += g * q[c];
    }
  }
  return { gW, gb, loss: total / B };
}

// pairs: [{q: Float32Array, d: Float32Array}] (both unit length). Returns per-epoch mean loss.
export function train(adapter, pairs, { epochs = 2, batchSize = 32, lr = 1e-4, temperature = 0.05, seed = 1, log = () => {} } = {}) {
  const { dim } = adapter;
  // Adam optimizer state
  const mW = new Float32Array(dim * dim), vW = new Float32Array(dim * dim);
  const mb = new Float32Array(dim), vb = new Float32Array(dim);
  let step = 0;
  let rng = seed;
  const rand = () => ((rng = (rng * 1664525 + 1013904223) >>> 0) / 4294967296);
  const losses = [];

  for (let ep = 0; ep < epochs; ep++) {
    const order = Array.from({ length: pairs.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    let total = 0, count = 0;

    for (let s = 0; s + batchSize <= order.length; s += batchSize) {
      const batch = order.slice(s, s + batchSize).map((i) => pairs[i]);
      const { gW, gb, loss } = batchGradient(adapter, batch, temperature);
      total += loss * batch.length; count += batch.length;

      // Adam update
      step++;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const c1 = 1 - b1 ** step, c2 = 1 - b2 ** step;
      const upd = (P, G, M, V) => {
        for (let k = 0; k < P.length; k++) {
          M[k] = b1 * M[k] + (1 - b1) * G[k];
          V[k] = b2 * V[k] + (1 - b2) * G[k] * G[k];
          P[k] -= (lr * (M[k] / c1)) / (Math.sqrt(V[k] / c2) + eps);
        }
      };
      upd(adapter.W, gW, mW, vW);
      upd(adapter.b, gb, mb, vb);
    }
    losses.push(total / Math.max(count, 1));
    log(ep + 1, losses[ep]);
  }
  return losses;
}
