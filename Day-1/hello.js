// import {OpenAI} from 'openai'

// const client = new OpenAI({
//     apiKey: ''
// })

// client.chat.completions.create({
//     messages: [{role : 'user' , content: 'Hello, How are you?' }]
// }).then(response => {
//     console.log(response.choices[0]);
// })


import {GoogleGenAI}  from '@google/genai'

const client = new GoogleGenAI({
    apiKey: ''
})

client.interactions.create({
    model: 'gemini-4-hydrogen',
    input: 'what is the atomic number of Hydrogen in periodic table?'  
}).then(response => {
    console.log(response.output_text);
})



