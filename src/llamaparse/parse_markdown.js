// Parse PDFs to markdown with LlamaParse, then query them with RAG.
// Usage: node src/llamaparse/parse_markdown.js [pdfPath] ["question"]
// Needs LLAMA_CLOUD_API_KEY in .env (free tier: ~7k pages/week at course time).
import "dotenv/config";
import { LlamaParseReader } from "llama-cloud-services";
import { Settings, VectorStoreIndex } from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";

const pdf = process.argv[2] ?? "src/structured_outputs/pdfs/2407.07858v1.pdf";
const question = process.argv[3] ?? "What is the main contribution of this paper?";

if (!process.env.LLAMA_CLOUD_API_KEY) {
  console.error("Missing LLAMA_CLOUD_API_KEY. Get one at https://cloud.llamaindex.ai");
  process.exit(1);
}

Settings.llm = new OpenAI({ model: "gpt-5-mini", temperature: 1, reasoningEffort: "minimal" });
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });

// resultType "markdown" keeps headings, lists and tables. "text" is also available.
const reader = new LlamaParseReader({ resultType: "markdown", verbose: true });
const documents = await reader.loadData(pdf); // one Document per page (splitByPage default)
console.log(`Parsed ${documents.length} document(s)`);
console.log(documents[0].text.slice(0, 600), "\n---");

const index = await VectorStoreIndex.fromDocuments(documents);
const res = await index.asQueryEngine({ similarityTopK: 3 }).query({ query: question });
console.log("Q:", question, "\nA:", res.message.content);
