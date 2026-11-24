import dotenv from "dotenv";
import { Settings } from "llamaindex";
import { OpenAIEmbedding } from "@llamaindex/openai";

// Load OPENAI_API_KEY / GOOGLE_API_KEY from .env
dotenv.config();

// Set the embedding model globally. The SAME model must be used for ingestion and
// retrieval, otherwise query vectors and stored vectors live in different spaces.
export const embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });
Settings.embedModel = embedModel;
