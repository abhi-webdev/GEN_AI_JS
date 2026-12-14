import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { GoogleGenAI } from '@google/genai';
import { QdrantVectorStore } from '@langchain/qdrant';
import { Embeddings } from '@langchain/core/embeddings';

async function generateVectorEmbaddingForFile(filePath) {
  // load the pdf into the document
  const loader = new PDFLoader(filePath);
  const document = await loader.load();

  // Initilize the embadding model using @google/genai (supports AQ. keys)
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
  // The vector store
  const vectorStore = await QdrantVectorStore.fromExistingCollection(
    embeddings,
    {
      url: `http://localhost:6333`,
      collectionName: 'chaicode-docs',
    },
  );

  await vectorStore.addDocuments(document);

  console.log('All the docoment are indexed..');
}

generateVectorEmbaddingForFile('sf.pdf');
