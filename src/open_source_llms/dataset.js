import fs from "node:fs";

// Same golden dataset as the evaluation lesson (copied, not regenerated),
// so scores here are comparable with the earlier tables.
const DATASET_PATH = "src/open_source_llms/rag_eval_dataset.json";

export function loadDataset() {
  return JSON.parse(fs.readFileSync(DATASET_PATH, "utf-8"));
}
