// Method 2: crawl with a real headless browser (the Crawl4AI equivalent).
// Playwright renders JavaScript, then Turndown converts the HTML to markdown,
// which keeps headers, lists and code blocks (good for RAG).
import { chromium } from "playwright";
import TurndownService from "turndown";
import { urls } from "./urls.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function crawl(list = urls, delayMs = 1000) {
  const td = new TurndownService({ headingStyle: "atx", codeBlockStyle: "fenced" });
  const browser = await chromium.launch();
  const pages = [];
  try {
    for (const url of list) {
      try {
        const page = await browser.newPage();
        await page.goto(url, { waitUntil: "networkidle", timeout: 80000 });
        const title = await page.title();
        // Keep only the main content: drops nav, header, footer, sidebars, scripts.
        const html = await page.evaluate(() => {
          const root = document.querySelector("main") || document.querySelector("article") || document.body;
          root.querySelectorAll("nav, header, footer, aside, script, style, svg, img").forEach((n) => n.remove());
          return root.innerHTML;
        });
        await page.close();
        const text = td.turndown(html).replace(/\n{3,}/g, "\n\n").trim();
        if (text.split(/\s+/).length >= 50) pages.push({ url, title, text }); // word_count_threshold
      } catch (e) {
        console.error(`Error crawling ${url}: ${e.message}`);
      }
      await sleep(delayMs);
    }
  } finally {
    await browser.close();
  }
  return pages;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const pages = await crawl();
  console.log("pages:", pages.length);
  if (pages[0]) console.log(pages[0].title, "|", pages[0].text.length, "chars\n", pages[0].text.slice(0, 600));
}
