// LLM-as-a-judge node post-processors for LlamaIndex.TS.
// A post-processor is any object with postprocessNodes(nodes, query) -> nodes. It runs between
// the retriever (top-k by cosine similarity) and the response synthesizer.
//
//  1) RankJudge  (RankGPT idea, listwise): show ALL chunks in one prompt, ask for a ranking.
//     LlamaIndex Python ships RankGPTRerank; LlamaIndex.TS does not, so this is our own version.
//  2) ScoreJudge (the lesson's custom judge, pointwise): ask for a 0-1 score per chunk.
//
// Both use schema-enforced output (zod) so we never have to parse free text. Both fall back to
// the original similarity order if the model's answer is unusable (the course version crashes).
import "dotenv/config";
import OpenAI from "openai";
import { z } from "zod";
import { zodTextFormat } from "openai/helpers/zod";

const client = new OpenAI();
const MODEL = "gpt-5-mini";
const CHUNK_CHARS = 1500; // cap per chunk in the judge prompt, to save tokens

const ask = async (schema, name, instructions, input) => {
  const r = await client.responses.parse({
    model: MODEL,
    reasoning: { effort: "minimal" },
    instructions,
    input,
    text: { format: zodTextFormat(schema, name) },
  });
  return r.output_parsed;
};

const queryText = (q) => (typeof q === "string" ? q : q?.query ?? String(q));
const show = (nodes) =>
  nodes.map((n, i) => `<PASSAGE id="${i + 1}">\n${n.node.getContent("llm").slice(0, CHUNK_CHARS)}\n</PASSAGE>`).join("\n");

export class RankJudge {
  constructor({ topN = 3 } = {}) {
    this.topN = topN;
    this.calls = 0;
  }
  async postprocessNodes(nodes, query) {
    this.calls++;
    const Ranking = z.object({ ranking: z.array(z.number().int()) });
    const out = await ask(
      Ranking,
      "ranking",
      `You rank passages by how useful they are for answering a query. Return "ranking": the passage ids
(1..${nodes.length}) ordered from most to least relevant. Include every id exactly once.`,
      `<QUERY>${queryText(query)}</QUERY>\n${show(nodes)}`,
    );
    const seen = new Set();
    const order = out.ranking.filter((id) => id >= 1 && id <= nodes.length && !seen.has(id) && seen.add(id));
    for (let i = 1; i <= nodes.length; i++) if (!seen.has(i)) order.push(i); // missing ids keep their place
    this.lastOrder = order;
    return order.slice(0, this.topN).map((id) => nodes[id - 1]);
  }
}

export class ScoreJudge {
  constructor({ topN = 3 } = {}) {
    this.topN = topN;
    this.calls = 0;
  }
  async postprocessNodes(nodes, query) {
    this.calls++;
    const Scores = z.object({
      scores: z.array(z.object({ id: z.number().int(), score: z.number() })),
    });
    const out = await ask(
      Scores,
      "scores",
      `Score each passage from 0 to 1 for how relevant it is to the query (1 = directly answers it,
0 = unrelated). Return one entry per passage, using the passage id (1..${nodes.length}).`,
      `<QUERY>${queryText(query)}</QUERY>\n${show(nodes)}`,
    );
    const byId = new Map(out.scores.map((s) => [s.id, s.score]));
    const scored = nodes.map((n, i) => ({ n, s: byId.get(i + 1) ?? -1 })); // unscored => last
    this.lastScores = scored.map((x) => x.s);
    scored.sort((a, b) => b.s - a.s);
    return scored.slice(0, this.topN).map((x) => ({ node: x.n.node, score: x.s }));
  }
}
