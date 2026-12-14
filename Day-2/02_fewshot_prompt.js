// 2. Few Short prompt -> give instuction with some example

import {GoogleGenAI} from '@google/genai'

const client = new GoogleGenAI({
    apiKey: '',
}) 

async function few_short() {
    const result = await client.interactions.create({
        model: 'gemini-2.5-pro',
        input: `what is 2 + 2 equal, and what is 2 * 2 equal?
        example : 
        - what is 5 + 4 equal?
        expected output: 9 (nine)
        - what is 5 * 4 equal?
        expected output: 5 * 4 = 20

        `
    })

    console.log(result.output_text);
    
}

few_short()