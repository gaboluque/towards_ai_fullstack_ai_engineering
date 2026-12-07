// Small-to-big retrieval ("sentence window"): index single SENTENCES, but hand the LLM each sentence
// together with the 3 sentences on either side.
//   SentenceWindowNodeParser  -> one node per sentence; metadata.originalText = the sentence,
//                                metadata.window = the sentence plus its neighbours
//   MetadataReplacementPostProcessor -> after retrieval, swaps node text for metadata.window
// Both exist in LlamaIndex.TS 0.12.1 (unlike the reranker/query-variation classes of earlier lessons).
import "dotenv/config";
import { SentenceWindowNodeParser, MetadataReplacementPostProcessor, MetadataMode } from "llamaindex";
import { loadDocuments } from "../more_chunks/build_index.js";
import { BM25Retriever } from "../hybrid_search/bm25.js";

export const WINDOW_SIZE = 3;

// The course drops documents over 8000 tokens, "to keep the node count manageable".
export const textOf = (n) => n.getContent(MetadataMode.NONE);

export function sentenceNodes({ windowSize = WINDOW_SIZE, maxTokens = 8000 } = {}) {
  const docs = loadDocuments().filter((d) => d.metadata.tokens < maxTokens);
  // TS has no fromDefaults(); pass the options to the constructor. Key names follow TS defaults (originalText).
  const parser = new SentenceWindowNodeParser({
    windowSize,
    windowMetadataKey: "window",
    originalTextMetadataKey: "originalText",
  });
  return { docs, nodes: parser.getNodesFromDocuments(docs) };
}

// Keyword retriever over the SENTENCES only (original_text). The node's own text is the sentence, and the
// window metadata is not searched, which is the whole point: small units to locate, big units to read.
//
// Gotcha: node.getContent("none") (lowercase, used by earlier lessons) is NOT MetadataMode.NONE ("NONE"); it
// falls through and returns metadata + text. Here that would put the whole window into the index, so we
// index lightweight proxies that expose only the sentence, then map hits back to the real nodes.
export function sentenceRetriever(nodes, { withTitle = false } = {}) {
  const proxies = nodes.map((n) => ({
    metadata: { title: withTitle ? n.metadata.title : "" },
    getContent: () => n.getContent(MetadataMode.NONE),
    real: n,
  }));
  const bm25 = new BM25Retriever(proxies);
  return { retrieve: (q, k) => bm25.retrieve(q, k).map((h) => ({ node: h.node.real, score: h.score })) };
}

// Retrieve top-k sentences, then expand each to its window (what the course's query engine does).
export async function retrieveWindows(retriever, query, k) {
  // The TS post-processor overwrites the node's text IN PLACE; the retriever hands back its stored nodes, so
  // we clone first, otherwise the first query would permanently replace the sentence by its window.
  const hits = retriever.retrieve(query, k).map((h) => ({ ...h, node: h.node.clone() }));
  return new MetadataReplacementPostProcessor("window").postprocessNodes(hits);
}
