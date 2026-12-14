import {ai, GEMINI_MODEL} from "./src/config/gemini.js"

async function testGemini() {
    const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: "Explain RAG in one simple sentence"
    })
    console.log(response.text);
    
}

testGemini().catch(console.error)

