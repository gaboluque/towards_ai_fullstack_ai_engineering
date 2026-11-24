import fs from "fs";
import csv from "csv-parser";

export const readCsv = async (filePath) => {
  const results = [];

  return new Promise((resolve) => {
    fs.createReadStream(filePath)
      .pipe(csv())
      .on("data", (data) => results.push(data))
      .on("end", () => {
        resolve(results);
      });
  });
};
