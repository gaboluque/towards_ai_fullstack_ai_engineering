import "./setup.js";
import { createHash } from "node:crypto";
import { Document, NodeRelationship } from "llamaindex";
import { TokenTextSplitter } from "llamaindex/node-parser";
import { TransformComponent } from "@llamaindex/core/schema";
import { readCsv } from "../read_csv.js";

// 1. Documents with reproducible ids: "doc_0" is always the first article.
export async function loadDocuments() {
  const articles = await readCsv("mini-llama-articles.csv");
  return articles.map(
    (article, idx) =>
      new Document({
        id_: `doc_${idx}`,
        text: article.content,
        metadata: { title: article.title, url: article.url, source_name: article.source },
      }),
  );
}

// 2. Deterministic chunk ids. The JS splitters have no `id_func` option,
// so this transformation runs AFTER the splitter and rewrites
// each chunk id to sha256(parentDocId + chunkIndex), same formula as the course.
export const deterministicIds = new TransformComponent((nodes) => {
  const counters = new Map(); // parent doc id -> next chunk index
  for (const node of nodes) {
    const parentId = node.relationships[NodeRelationship.SOURCE]?.nodeId;
    const i = counters.get(parentId) ?? 0;
    counters.set(parentId, i + 1);
    node.id_ = createHash("sha256").update(parentId + i).digest("hex");
  }
  return nodes;
});

// 3. Course settings: 512-token chunks, 128 overlap, split on spaces.
export const textSplitter = new TokenTextSplitter({
  separator: " ",
  chunkSize: 512,
  chunkOverlap: 128,
});
