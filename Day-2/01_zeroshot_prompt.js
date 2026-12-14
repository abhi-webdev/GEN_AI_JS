
// 1. Zero short prompting :  -> Direct Instruction

import {GoogleGenAI} from '@google/genai'

const client = new GoogleGenAI({
    apiKey: ''
})

async function main() {
    const result = await client.interactions.create({
        model: 'gemini-4-hydrogen',
        input: "What is prompt Engineering."
    })

    console.log(result.output_text);
    
}
main()


// 2. Few Short prompting -> Direct instruction but with some example