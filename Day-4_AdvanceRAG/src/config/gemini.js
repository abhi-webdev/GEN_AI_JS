import "dotenv/config"
import { GoogleGenAI } from "@google/genai"

if (!process.env.GEMINI_API_KEY) {
    throw new Error("GEMINI_API_KEY is missing")
}

export const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
})

export const GEMINI_MODEL = process.env.GEMINI_MODEL
export const EMBEDDING_MODEL  = process.env.GEMINI_EMBEDDING_MODEL