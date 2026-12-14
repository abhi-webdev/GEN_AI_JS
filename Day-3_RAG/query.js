
import { GoogleGenAI } from '@google/genai';
import { QdrantVectorStore } from '@langchain/qdrant';
import { Embeddings } from '@langchain/core/embeddings';

async function query(userQuery) {
    // convert user query into vector embbading
    const ai = new GoogleGenAI({
        apiKey: '',
      });
      const embeddings = new Embeddings({});
      embeddings.embedDocuments = async (texts) => {
        const allEmbeddings = [];
        const batchSize = 20;
        for (let i = 0; i < texts.length; i += batchSize) {
          const batch = texts.slice(i, i + batchSize);
          console.log(
            `Embedding batch ${Math.floor(i / batchSize) + 1} of ${Math.ceil(texts.length / batchSize)}...`,
          );
          const res = await ai.models.embedContent({
            model: 'gemini-embedding-001',
            contents: batch,
            config: { outputDimensionality: 1536 }, // Matches your Qdrant 1536 config
          });
          allEmbeddings.push(...res.embeddings.map((e) => e.values));
    
          // Wait 20s before the next batch to stay under the 30k tokens/min free tier limit
          if (i + batchSize < texts.length) {
            await new Promise((resolve) => setTimeout(resolve, 20000));
          }
        }
        return allEmbeddings;
      };
      embeddings.embedQuery = async (text) => {
        const res = await ai.models.embedContent({
          model: 'gemini-embedding-001',
          contents: text,
          config: { outputDimensionality: 1536 },
        });
        return res.embeddings[0].values;
      };
    // search the vector into the qdrant

    const vectorStore = await QdrantVectorStore.fromExistingCollection(
    embeddings,
    {
      url: `http://localhost:6333`,
      collectionName: 'chaicode-docs',
    },
  );

    // get siminlar vector into chunks 
    const vectorRetriver = vectorStore.asRetriever({k : 5})
    const result = await vectorRetriver.invoke(userQuery)
    // feed those chunks to LLM model to do this simple chat (user message)

    const SYSTEM_PROMPT =  `
    you are an expert in answering user query based on the provided context about the content. Do not answer anything beyond what is not provided.

    Always also answer the userin short and tell on which page number that content are available.

    you are fnding the Rag Pipeline to finding the actual rag to for the pipeline. Here we are going to in

    user Document
    ${result.map(e => JSON.stringify({pageContent : e.pageContent, pageNumber: e.metadata.loc.pageNumber})).join('\n\n')}
    `

    const llmResponse = await ai.interactions.create({
      model: "gemini-3.5-flash",
      system_instruction: SYSTEM_PROMPT,
      input: [
        {
          type: 'user_input',
          content: [
            {
              type: 'text',
              text: userQuery
            }
          ]
        }
      ]
    })

    console.log(llmResponse.output_text);
    
}

query("Whats is callback chaining?")