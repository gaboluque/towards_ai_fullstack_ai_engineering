// Part 3: the better option when it exists: get the structured data straight from an API.
// arXiv's free API returns title, authors, abstract, categories, dates as Atom XML. No LLM, no cost.
// Usage: node src/structured_outputs/arxiv_api.js [arxiv-id]
const id = process.argv[2] ?? "2407.07858";
const res = await fetch(`https://export.arxiv.org/api/query?id_list=${id}`);
const xml = await res.text();
const pick = (tag) => xml.match(new RegExp(`<entry>[\\s\\S]*?<${tag}[^>]*>([\\s\\S]*?)</${tag}>`))?.[1]?.replace(/\s+/g, " ").trim();
const authors = [...xml.matchAll(/<author>\s*<name>(.*?)<\/name>/g)].map((m) => m[1]);
console.log({
  title: pick("title"),
  published: pick("published"),
  authors: authors.length + " authors, first: " + authors[0],
  abstract: pick("summary")?.slice(0, 200) + "...",
});
