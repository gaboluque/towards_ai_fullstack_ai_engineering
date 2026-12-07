// Keyword search, built by hand. LlamaIndex.TS has no keyword-table index (the course uses Python's
// SimpleKeywordTableIndex), so we implement BM25, the ranking the lesson names, in ~40 lines.
//
// BM25 score of a chunk for a query = sum over query words w of
//   idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avgLen))
//   idf: rare words weigh more.  tf term: repeating a word helps, but with diminishing returns (k1).
//   len/avgLen: long chunks are not favoured just for being long (b).
const STOP = new Set("a an and are as at be by for from how in is it of on or that the this to was what when which who why with does do can".split(" "));

// "KOSMOS-2" -> ["kosmos", "2"]; lowercase, split on non-alphanumerics, drop stopwords.
export const tokenize = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((w) => !STOP.has(w));

export class BM25Retriever {
  constructor(nodes, { k1 = 1.5, b = 0.75, topK = 10 } = {}) {
    Object.assign(this, { k1, b, topK, nodes });
    this.tf = nodes.map((n) => {
      const m = new Map();
      for (const w of tokenize(`${n.metadata.title ?? ""} ${n.getContent("none")}`)) m.set(w, (m.get(w) ?? 0) + 1);
      return m;
    });
    this.len = this.tf.map((m) => [...m.values()].reduce((a, c) => a + c, 0));
    this.avgLen = this.len.reduce((a, c) => a + c, 0) / nodes.length;
    // Inverted index: word -> chunk positions that contain it (this is what makes keyword search fast).
    this.postings = new Map();
    this.tf.forEach((m, i) => m.forEach((_, w) => (this.postings.get(w) ?? this.postings.set(w, []).get(w)).push(i)));
  }

  retrieve(query, topK = this.topK) {
    const N = this.nodes.length;
    const scores = new Map();
    for (const w of new Set(tokenize(query))) {
      const docs = this.postings.get(w);
      if (!docs) continue;
      const idf = Math.log(1 + (N - docs.length + 0.5) / (docs.length + 0.5));
      for (const i of docs) {
        const tf = this.tf[i].get(w);
        const s = (idf * tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + (this.b * this.len[i]) / this.avgLen));
        scores.set(i, (scores.get(i) ?? 0) + s);
      }
    }
    return [...scores].sort((a, b) => b[1] - a[1]).slice(0, topK).map(([i, score]) => ({ node: this.nodes[i], score }));
  }
}
