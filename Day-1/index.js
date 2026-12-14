
// step: 1->  Tokanization --- Natural Languag -> Number of Tokens 
import {get_encoding} from 'tiktoken'

const encoderforgpt2 = get_encoding('gpt2')
const encode = encoderforgpt2.encode('Hello, I am Abhimanyu')

console.log(encode);

const decode = encoderforgpt2.decode(encode)
console.log(decode);
console.log(new TextDecoder().decode(decode));


/* step 2: Embedding -> words carries real meaning in the world (Efil tower is in the paris)   
Embadding me ek tokan ko real meaning ke upar map karna hota hai, (vector embbading Visalization) 
*/


/* step 3: postional Encoding -> add some more extra data about the positions, so that two differnt postiton you got some different meaning of that positions 

    -> Single head(Self) attention-> you let tokens talks to each other 
        Definition -> allow to model to look in the different words in the sequence simultaniously and determine which ones are most relevant to each other(Context awear)
    -> Multi head attention




step 4: Feed forword: -> From here Neural network starts here -> generate the next token 


-------- phases of model (LLM)  ---------------
 1. Traning phase ->you gives some input string and you get some output and compare with their actual response (Cross enthropy loss). You gives again input according to your actual right response (Back propogation), Then you get real response from the next time.

 2. Infrensing phase (that means we use model) -> everything is same steps like traning phase, only you do not use (back propogation)


*/






