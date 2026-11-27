// Natural-language parsing instructions + premium/continuous options.
// Usage: node src/llamaparse/instructions.js [pdfPath]
import "dotenv/config";
import { LlamaParseReader } from "llama-cloud-services";

const pdf = process.argv[2] ?? "src/structured_outputs/pdfs/2407.07858v1.pdf";
if (!process.env.LLAMA_CLOUD_API_KEY) {
  console.error("Missing LLAMA_CLOUD_API_KEY. Get one at https://cloud.llamaindex.ai");
  process.exit(1);
}

const reader = new LlamaParseReader({
  resultType: "markdown",
  parsingInstruction: "Render every table as markdown and describe each figure in one sentence.",
  // premiumMode: true,   // paid: better headings, LaTeX equations, image captions
  // continuousMode: true // beta: merge tables that span pages
  // targetPages: "0,1",  // parse only some pages (saves credits while testing)
  verbose: true,
});
const docs = await reader.loadData(pdf);
console.log(docs[0].text.slice(0, 1000));
