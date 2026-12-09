// Sanity check for the hand-written gradients in adapter.js: compare them with finite differences
// (nudge each parameter by +-eps, see how the loss moves). No API key or data needed.
// Usage: node src/embedding_finetune/gradcheck.js
import { LinearAdapter, batchGradient } from "./adapter.js";
import { normalize } from "./embed.js";

const dim = 6, B = 5, T = 0.1;
let s = 7; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) - 0.5;
const rv = () => normalize(Array.from({ length: dim }, rnd));
const batch = Array.from({ length: B }, () => ({ q: rv(), d: rv() }));

const a = new LinearAdapter(dim);
for (let i = 0; i < a.W.length; i++) a.W[i] += 0.2 * rnd(); // move off the identity so the check is not trivial
for (let i = 0; i < dim; i++) a.b[i] = 0.1 * rnd();

const { gW, gb } = batchGradient(a, batch, T);
const lossAt = () => batchGradient(a, batch, T).loss;
const eps = 1e-3;
let worst = 0;
const check = (arr, grad, name) => {
  for (let k = 0; k < arr.length; k++) {
    const old = arr[k];
    arr[k] = old + eps; const lp = lossAt();
    arr[k] = old - eps; const lm = lossAt();
    arr[k] = old;
    const numeric = (lp - lm) / (2 * eps);
    const err = Math.abs(numeric - grad[k]) / Math.max(1e-3, Math.abs(numeric) + Math.abs(grad[k]));
    worst = Math.max(worst, err);
  }
  console.log(`${name}: checked ${arr.length} parameters`);
};
check(a.W, gW, "W");
check(a.b, gb, "b");
console.log(`worst relative error: ${worst.toExponential(2)} ${worst < 1e-2 ? "(OK)" : "(MISMATCH)"}`);
