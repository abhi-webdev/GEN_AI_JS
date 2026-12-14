![alt text](image.png)

original Input -> more Absreaction or less Abstraction -> step back prompting -> increase more question of the origional Input -> filter -> multipal database (auth, vector db, S3) -> more result -> Ranking -> LLM(Top 5) -> C-RAG (corrective rag) -> Rating out of 10 -> condition (if rating < 6) -> Rewrite 

Guardrails AI is a Python framework and platform that helps developers validate LLM inputs and outputs, enforce safety rules, and structure model responses


HyDe -> Hypothetical Document Embadding -> In AI, HyDE stands for Hypothetical Document Embeddings, a retrieval technique used in Retrieval-Augmented Generation (RAG) where an LLM writes a draft "hypothetical answer" to a user's query, converts that draft into an embedding vector, and uses it to search a vector database instead of embedding the raw query directly.




Advanced RAG Pipeline — From Start to End
Since you have already worked with basic RAG using Gemini, LangChain, PDF documents and Qdrant Vector Database, you can think of Advanced RAG as an improved version of that same pipeline, with additional steps to improve retrieval quality, accuracy and the reliability of the final answer.

The main difference is:
- Basic RAG: Search for relevant information and generate an answer.
- Advanced RAG: Understand the question, improve the search, retrieve information, filter and rank it, generate an answer, and potentially validate that answer.
Let's understand this using a practical example that you can also implement as a project.
1. Real-world example: Amazon customer support AI
Imagine you are building an AI customer support chatbot for Amazon.

You have thousands of documents containing:
- Product return policies
- Refund policies
- Product replacement policies
- Delivery information
- Warranty policies
- Payment and cancellation policies
A customer asks:

"I purchased a laptop 5 days ago, but its screen is damaged. Can I get my money back?"

The AI needs to understand the question, find the correct policy, and provide an accurate answer instead of generating information from its own knowledge.

For this example, we will use fictional Amazon-like policies to understand the architecture, not actual Amazon policies.
2. Complete Advanced RAG architecture
Your reference image divides the architecture into three major stages: Pre-Retrieval, Retrieval and Post-Retrieval.
User Query
Can I get a refund for my damaged laptop?

1. Pre-Retrieval
Understand and improve the queryQuery Translation


Query Construction


Query Routing


Query Expansion





2. Retrieval
Search and retrieve relevant documentsSemantic Search


Keyword Search


Hybrid Search


Metadata Filtering


Indexing Optimization


Reranking



Vector Database / Knowledge Base




3. Post-Retrieval
Refine information and generate an answerContext Refinement


Prompt Engineering


LLM Generation


Feedback & Validation



Final Response
Accurate, relevant and grounded in retrieved policies

Before these three stages can work, you need to prepare your knowledge base.
Stage 0 — Document ingestion and indexing
This is the process you perform before a user asks any question.

Suppose you have these documents:
Document	Information
return_policy.pdf	Product return conditions
refund_policy.pdf	Refund eligibility and processing
laptop_policy.pdf	Laptop-specific policies
delivery_policy.pdf	Shipping and delivery
warranty_policy.pdf	Product warranty

How documents are processed

PDF Documents
Load documents using PDFLoader



Text Chunking
Split large documents into smaller pieces



Embedding Model
Convert text chunks into numerical vectors



Qdrant Vector Database
Store vectors, original text and metadata


For example, after chunking, your documents contain:
Chunk ID	Text content
C1	Damaged laptops can be returned within 7 days.
C2	Refunds are processed after product inspection.
C3	Clothing can be returned within 30 days.
C4	Standard laptop warranty is 1 year.
C5	Approved refunds are credited within 5–7 business days.
C6	Damaged laptops are eligible for replacement.

Each chunk is converted into a vector using an embedding model.
{
  "id": 1,
  "vector": [0.023, -0.045, 0.087, 0.012],
  "payload": {
    "text": "Damaged laptops can be returned within 7 days.",
    "category": "electronics",
    "product": "laptop",
    "source": "laptop_policy.pdf"
  }
}


The vector above is shortened for illustration.

Now your database is ready to answer user queries.

Stage 1 — Pre-Retrieval
Main objective: Improve the user's question before searching the database.

Sometimes users ask questions that are incomplete, confusing, informal or difficult for a search system to understand.

Original user query:
I purchased a laptop 5 days ago, but its screen is damaged. Can I get my money back?

Your diagram contains four techniques in this stage.
1.1 Query Translation
Query translation means transforming the original question into a form that is more suitable for retrieval.
Original queryMy laptop screen is damaged. Can I get my money back?
LLM rewrites the query
Translated queryWhat is the refund eligibility and return policy for a laptop received with a damaged screen within 5 days of purchase?

Now the search system can understand the user's intention more clearly.

Common techniques include query rewriting, query decomposition, step-back prompting and HyDE (Hypothetical Document Embeddings).

Why do we need it? The way users ask questions is often different from the way information is written inside documents.
1.2 Query Construction
Query construction converts a natural language question into a structured query that a database or search engine can understand.

From the user's question, the LLM extracts:
{
  "search_query": "damaged laptop refund eligibility",
  "filters": {
    "category": "electronics",
    "product": "laptop"
  },
  "purchase_age_days": 5,
  "intent": "refund"
}


Now instead of blindly searching all documents, the system can search within relevant categories.

Query construction can also generate SQL, Cypher or vector database filter queries, depending on the data source.

Difference: Query translation improves the language of the question, whereas query construction builds a machine-readable search request.
1.3 Query Routing
Query routing decides where the question should go.

Suppose your application contains multiple knowledge sources.
User Query

LLM Query Router
Identifies the intent
Policy DB
Refund and returnsSelected


Order DB
Order tracking

Product DB
Specifications



User question	Selected source
Where is my order?	Order database
How much RAM does this laptop have?	Product database
Can I return my laptop?	Policy vector database
Hello, how are you?	Direct LLM response

For our example, the router selects the policy database. If the customer wants to verify their actual order eligibility, it may also route to the order database.
1.4 Query Expansion
Query expansion generates multiple related search queries from the original question.

Instead of searching only one question, we search multiple variations.
Can I get a refund for my damaged laptop?

LLM generates multiple queries

1

Damaged laptop return policy

2

Laptop refund eligibility within 7 days

3

Defective electronics replacement policy

4

Refund processing time for damaged products


This helps retrieve relevant documents that might have been missed by a single query.

For example, the user says "money back," but the document uses the word "refund." Query expansion helps bridge that gap.
Output of Pre-Retrieval
At the end of this stage, we have a better-understood question, multiple search queries, metadata filters and the selected knowledge source.

We are now ready to search.

Stage 2 — Retrieval
Main objective: Find the most relevant information from the knowledge base.

This is where your embedding model and Qdrant database come into action.
2.1 Semantic Search
Semantic search finds documents based on their meaning, rather than only matching exact words.

For example:

User query: "Can I get my money back?"

Document text: "Customers are eligible for a refund."

Even though the words are different, their meaning is similar.
Conceptual representation of semantic similarity in vector space
Query vector

Relevant chunks

Other chunks


The process is:
1. Convert the user query into an embedding.
2. Compare it with stored document embeddings.
3. Calculate similarity using a metric such as cosine similarity.
4. Return the most similar chunks.
This is essentially what you implemented earlier using Gemini embeddings and Qdrant.
2.2 Keyword Search
Keyword search retrieves documents based on specific words or terms.

Search query:

Laptop damaged refund

The search engine looks for documents containing these important terms.
Document text	Keyword match
Damaged laptop refund policy	High
Laptop replacement policy	Medium
Clothing return policy	Low

A popular keyword retrieval algorithm is BM25.

Keyword search is especially useful for exact information such as product IDs, error codes, technical terms, names and model numbers.

For example, searching for HP-15-FD1099 may benefit more from keyword search than semantic search.
2.3 Hybrid Search
Hybrid search combines semantic search and keyword search.
User Query
Semantic Search
Meaning-based
1. Refund policy

2. Return policy

3. Replacement policy


Keyword Search
Exact-term-based
1. Damaged laptop policy

2. Laptop refund policy

3. Laptop warranty



Result Fusion
Combine rankings and remove duplicates

Combined relevant documents
Better retrieval coverage

One popular technique to combine the rankings is Reciprocal Rank Fusion (RRF).
Search type	Understands meaning	Exact term matching
Semantic	Strong	Variable
Keyword	Limited	Strong
Hybrid	Strong	Strong

Hybrid search is often a good choice for production RAG applications.
2.4 Metadata Filtering
Metadata filtering restricts the search using additional information stored with each document.

Suppose your database contains 10,000 chunks.
All document chunks

10,000




Category = Electronics

2,000




Product = Laptop

300




Retrieved candidates

20




Illustrative search-space reduction, not to scale.
Example Qdrant filter:
{
  "must": [
    {
      "key": "category",
      "match": {
        "value": "electronics"
      }
    },
    {
      "key": "product",
      "match": {
        "value": "laptop"
      }
    }
  ]
}


This prevents irrelevant documents such as clothing and grocery policies from appearing in the results.

However, filters should not be unnecessarily strict, because some general refund policies may also apply to laptops.
2.5 Indexing Optimization
Imagine your vector database contains 1 million vectors.

Comparing the query against every vector can become expensive.

Indexing optimization helps the database find relevant vectors efficiently.
Without optimized index
Compare against every vector in an exhaustive search.

With optimized index
Navigate promising candidates using an approximate index.


Common techniques:
Technique	Purpose
HNSW	Fast graph-based vector search
IVF	Organize vectors into clusters
Quantization	Reduce vector memory consumption
Payload indexing	Improve metadata filtering
Chunking optimization	Improve the quality of indexed information

Qdrant supports HNSW-based vector indexing.

Indexing optimization is mainly configured during database preparation, rather than performed from scratch for every user query.
2.6 Reranking
This is one of the most important concepts in Advanced RAG.

Suppose the initial retrieval system returns 20 documents. Not all 20 documents are equally relevant.

A reranker evaluates the relationship between the original question and each retrieved document more carefully.
Interactive reranking example

Initial retrievalAfter reranking

1.Damaged laptops can be returned within 7 days

0.98




2.Refunds require product inspection

0.94




3.Approved refunds take 5–7 business days

0.87




4.Laptop warranty is valid for 1 year

0.28




5.Clothing has a 30-day return policy

0.09





The reranker prioritizes the three documents most relevant to the refund question. Scores are illustrative.
Click on both options to understand how the document ranking changes.

A common production approach is:
- Retrieve the top 20–50 documents using a fast retriever.
- Evaluate them using a reranking model.
- Select the top 3–5 documents for the LLM.
Common reranking options include Cohere Rerank, BGE Reranker and cross-encoder models.

Retriever finds possible answers. Reranker identifies the best candidates.

Stage 3 — Post-Retrieval
Main objective: Convert retrieved information into an accurate, useful and grounded response.

At this point, we have already retrieved the relevant documents.
3.1 Context Refinement
Even after reranking, the retrieved documents may contain unnecessary text, repeated information and irrelevant paragraphs.

Suppose the retrieved chunk contains:
Before context refinementWelcome to our online shopping platform. We offer a wide range of electronics, clothing and accessories.

Damaged laptops can be returned within 7 days of purchase. Refunds are subject to product inspection.

Customers can also explore our latest offers and seasonal discounts.

After context refinementDamaged laptops can be returned within 7 days of purchase. Refunds are subject to product inspection.

Context refinement can include removing duplicate chunks, extracting relevant sentences, compressing long documents and organizing information.

This reduces token consumption, LLM cost and irrelevant context.
3.2 Prompt Engineering
Now we need to provide the refined context and the original user question to the LLM.

A properly structured prompt might look like this:
SYSTEM:
You are a customer support assistant.

RULES:
1. Answer using only the provided context.
2. Do not invent company policies.
3. If information is missing, say so.
4. Mention the relevant policy source.

CONTEXT:
- Damaged laptops can be returned within 7 days.
- Refunds require product inspection.
- Approved refunds take 5-7 business days.

USER QUESTION:
I purchased a laptop 5 days ago, but its
screen is damaged. Can I get my money back?

ANSWER:


Notice that the LLM receives relevant information instead of thousands of documents.
3.3 LLM Generation
Now the LLM, such as Gemini, GPT, Claude or Llama, generates the final answer using the provided context.

Customer Support AI

Based on our laptop return policy, your laptop is within the 7-day return window.

Since the screen is damaged, you can request a return. Your refund eligibility will be confirmed after the product inspection.

Once approved, the refund will be processed within 5–7 business days.

Sources: laptop_policy.pdf, refund_policy.pdf
The LLM is not generating a random policy. It is generating an answer grounded in the retrieved documents.
3.4 Feedback Loop
The feedback loop checks whether the generated answer is accurate, relevant and supported by the retrieved documents.

Suppose the LLM generates:
You will definitely receive your refund within 24 hours.

But the retrieved policy says 5–7 business days after approval.

The validation system detects this mismatch.
Generated Answer

Answer Evaluator
Is the answer supported by the context?
Valid answer
Return to user

Invalid answer
Rewrite, retrieve again or regenerate



The feedback loop can evaluate faithfulness, answer relevance, context relevance and hallucination.

It can also collect user feedback, such as thumbs up or thumbs down, to improve future retrieval strategies.

This does not necessarily mean the LLM automatically retrains itself.

4. Complete execution flow — Step-by-step simulation
Here is an interactive simulation of the entire pipeline. You can move through each stage and see how the original question is processed.
STEP 1 OF 13
Input















User submits a question
InputUser message


OutputI purchased a laptop 5 days ago. Its screen is damaged. Can I get my money back?

 Previous
Next step 


5. Basic RAG vs Advanced RAG
Basic RAG
User Query


Embedding


Vector Search


Retrieved Context


LLM


Final Answer



Advanced RAG
User Query


Query Optimization


Routing & Filtering


Hybrid Retrieval


Reranking


Context Refinement


LLM Generation


Validation


Final Answer




Feature	Basic RAG	Advanced RAG
Query understanding	Limited	Improved
Query rewriting	Usually no	Supported
Multiple queries	Usually no	Supported
Search method	Vector search	Hybrid search
Data source routing	Usually single source	Multiple sources
Reranking	Usually no	Supported
Context compression	Usually no	Supported
Answer validation	Usually no	Supported
Implementation	Simple	Complex
Latency and cost	Generally lower	Potentially higher
Accuracy	Baseline	Potentially higher

Advanced RAG does not guarantee better accuracy in every situation. Each additional technique should be evaluated against your application's requirements.
6. Another example you can personally relate to
Kisan Agri Connect — AI Agriculture Assistant
You can implement Advanced RAG inside your Kisan Agri Connect platform.

Suppose a farmer asks:
Mere paas 5 acre zameen hai aur mujhe gehun ki harvesting karni hai. Durg ke paas kaunsi machine rent par mil sakti hai?

Here is how your Advanced RAG system could handle it.
Pipeline component	What it does
Query Translation	Understands Hinglish and rewrites the question for retrieval
Query Construction	Extracts crop: wheat, land: 5 acres, location: Durg, purpose: harvesting
Query Routing	Selects rental database and agricultural knowledge base
Query Expansion	Searches wheat harvesters, combine harvesters and harvesting equipment
Semantic Search	Finds relevant machine types and agricultural guidance
Keyword Search	Matches equipment names and location terms
Hybrid Search	Combines relevant search results
Metadata Filtering	Filters rental equipment, location and work type
Indexing Optimization	Improves retrieval speed
Reranking	Prioritizes suitable equipment based on relevance
Context Refinement	Extracts machine details, rental price and availability
Prompt Engineering	Provides equipment data and farmer requirements to the LLM
LLM Generation	Generates a personalized equipment recommendation
Feedback Loop	Verifies that equipment details are supported by the database

For current rental prices and availability, the system should query your live SQL database instead of relying entirely on previously indexed documents.

This is a particularly useful project because it combines structured data retrieval, unstructured document retrieval, multilingual query processing and Advanced RAG.
7. How you should implement Advanced RAG practically
Since you are learning RAG with JavaScript, Gemini, LangChain and Qdrant, I suggest implementing these concepts gradually.
Advanced RAG learning checklist

0/20



Phase 1 — Basic RAG
[ ] Document loading
[ ] Text chunking
[ ] Gemini embeddings
[ ] Qdrant vector storage
[ ] Similarity search
[ ] LLM response generation


Phase 2 — Pre-Retrieval
[ ] Query rewriting
[ ] Multi-query expansion
[ ] Structured query construction
[ ] Query routing


Phase 3 — Advanced Retrieval
[ ] Metadata filtering
[ ] BM25 or sparse vector search
[ ] Hybrid search and result fusion
[ ] Reranking
[ ] Indexing optimization


Phase 4 — Post-Retrieval
[ ] Context compression
[ ] Prompt engineering
[ ] Source citations
[ ] Answer evaluation
[ ] Feedback loop


You do not need to implement every component for every RAG application. Query routing is useful when you have multiple sources, query expansion is useful when retrieval coverage is poor, and reranking is useful when initial results contain irrelevant documents.
8. Final revision notes
Remember the entire architecture using these three simple statements:

Pre-Retrieval — Understand the question
What exactly is the user searching for?


Retrieval — Find the right information
Which documents can answer the question?


Post-Retrieval — Generate the right answer
How can we provide an accurate, grounded response?


Think of Advanced RAG as an intelligent research assistant. Before answering, it understands what you need, searches the right sources, selects the most relevant information, removes unnecessary content, prepares the answer and checks whether that answer is supported by evidence.

That is the fundamental concept behind the Advanced RAG pipeline.
