// Method 1: scrape a known list of URLs with plain HTTP (the newspaper4k equivalent).
// fetch -> jsdom -> Readability (Firefox Reader View engine) extracts the main article text.
// Does NOT run JavaScript, so JS-rendered pages may come back thin.
import { JSDOM } from "jsdom";
import { Readability } from "@mozilla/readability";
import { urls } from "./urls.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function scrapeUrls(list = urls, delayMs = 1000) {
  const pages = [];
  for (const url of list) {
    try {
      const res = await fetch(url, { headers: { "User-Agent": "towards-ai-learning-bot/1.0" } });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const html = await res.text();
      const article = new Readability(new JSDOM(html, { url }).window.document).parse();
      if (article?.textContent?.trim().length > 0) {
        pages.push({ url, title: article.title, text: article.textContent.replace(/\n{3,}/g, "\n\n").trim() });
      }
    } catch (e) {
      console.error(`Error processing URL ${url}: ${e.message}`); // skip, don't abort the loop
    }
    await sleep(delayMs); // be polite: avoid hammering the server / getting blocked
  }
  return pages;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const pages = await scrapeUrls();
  console.log("pages:", pages.length);
  if (pages[0]) console.log(pages[0].title, "|", pages[0].text.length, "chars\n", pages[0].text.slice(0, 400));
}
