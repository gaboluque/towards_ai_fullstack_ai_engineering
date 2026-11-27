// Tests approach 2's plumbing without Tavily, using canned pages (no search key needed).
import { answerFromPages } from "./search_index.js";

const pages = [
  { url: "https://example.com/a", title: "Llama 4 overview", text: "Llama 4 Scout has 109B total parameters and 17B active per token across 16 experts. Llama 4 Maverick has 400B total parameters and 17B active with 128 experts." },
  { url: "https://example.com/b", title: "Behemoth", text: "Llama 4 Behemoth is a teacher model with roughly 2 trillion total parameters and 288B active parameters. It is not publicly released." },
  { url: "https://example.com/c", title: "Cooking", text: "To make pasta, boil salted water and cook for ten minutes." },
];
const res = await answerFromPages(pages, "How many parameters does each Llama 4 variant have?");
console.log(res.response);
for (const n of res.sourceNodes ?? []) console.log("Source:", n.node.metadata.url, n.score?.toFixed(4));
