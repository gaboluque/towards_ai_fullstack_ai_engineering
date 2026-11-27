import { z } from "zod";

// One logical section of a paper (Abstract, Introduction, a figure description...).
export const ResearchPaperData = z.object({
  content_title: z.string().nullable().describe("Extract or generate headlines and subheadlines (e.g. Abstract, Introduction, Methods). Include section titles and subsection headings."),
  content: z.string().nullable().describe("Complete text content of the section plus descriptions of visual elements (title/caption, description, key trends, architecture details, related insights). Do not summarize; extract all the content."),
});

export const ResearchPaperResponse = z.object({
  source_name: z.string().describe("The research paper title."),
  source_id: z.string().nullable().describe("Complete arXiv ID including prefix (e.g. arXiv:2405.07437v2). Null if there is none."),
  research_paper_data: z.array(ResearchPaperData).describe("Complete extracted data of this page range, without summarizing."),
});

export const SYSTEM_INSTRUCTION = `You are an expert in extracting structured data from research paper PDFs.

Your task is to process part of a research paper provided as a PDF and extract comprehensive, structured information: all text, headlines, and detailed descriptions of visual elements.

Guidelines:
1. Accurate extraction: extract all text with high precision. Do not summarize, paraphrase, or omit details.
2. Logical structure: one object per section (Abstract, Introduction, Methods, Results, Conclusion, Appendices). If a section has no visible headline, generate a descriptive title.
3. Complete information: merge text that spans columns or pages into coherent paragraphs.
4. Visual elements (figures, tables, graphs, architectures): include the exact title/caption, a detailed description of what it depicts, key trends/data points/comparisons, and architecture components and data flow for diagrams; add related insights from the surrounding text.
5. source_id: the arXiv ID with prefix (e.g. arXiv:2405.07437v2), or null if absent.`;
