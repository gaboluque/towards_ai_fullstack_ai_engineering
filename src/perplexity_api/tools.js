// Load the tool list from the course's Google Sheet (CSV export) into an array of row objects.
import { Readable } from "node:stream";
import csv from "csv-parser";

const SHEET_URL =
  "https://docs.google.com/spreadsheets/d/1gHB-aQJGt9Nl3cyOP2GorAkBI_Us2AqkYnfqrmejStc/export?format=csv";

export async function loadTools() {
  const res = await fetch(SHEET_URL);
  if (!res.ok) throw new Error(`Failed to retrieve the file: ${res.status}`);
  const text = await res.text();
  const rows = [];
  await new Promise((resolve, reject) =>
    Readable.from([text]).pipe(csv()).on("data", (r) => rows.push(r)).on("end", resolve).on("error", reject)
  );
  return rows;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const tools = await loadTools();
  console.log(tools.length, "tools; first:", tools[0]);
}
