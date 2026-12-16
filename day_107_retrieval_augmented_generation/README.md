# Retrieval-Augmented Generation (RAG)

## 1. Project Overview

Retrieval-Augmented Generation (RAG) is an architecture that combines information retrieval with language generation.

It enables an application to retrieve relevant information from an external knowledge base and use that information as context when generating answers.

Traditional language models primarily depend on information encoded during training. RAG extends this approach by retrieving information from documents, databases, knowledge repositories, and other external sources.

This project implements a complete foundational RAG pipeline in five programming languages:

1. Python 3
2. JavaScript (Node.js)
3. C++17
4. Java 17
5. PostgreSQL with pgvector

Each implementation independently demonstrates the same underlying retrieval workflow.

## 2. Problem Statement

Large language models can produce inaccurate information, lack access to newly updated documents, and struggle to identify specific information in large knowledge repositories.

RAG addresses these limitations by retrieving relevant information before generating an answer.

The implementation solves the following problems:

- Storing external knowledge.
- Dividing documents into manageable chunks.
- Converting textual information into numerical embeddings.
- Comparing query and document embeddings.
- Retrieving the most relevant passages.
- Selecting relevant contextual information.
- Generating answers supported by retrieved passages.
- Maintaining source references for retrieved information.

## 3. System Architecture

The implementation follows this architecture:

Document Collection
→ Document Validation
→ Text Preprocessing
→ Document Chunking
→ Embedding Generation
→ Vector Storage
→ Query Embedding
→ Similarity Search
→ Top-K Retrieval
→ Context Selection
→ Grounded Answer Generation

### Document ingestion

Documents are supplied to the application and validated before processing.

Each document contains:

- Document identifier.
- Original text.
- Generated document chunks.
- Numerical embeddings.

Duplicate document identifiers are rejected.

### Document chunking

Large documents are divided into smaller text sections.

The implementation uses:

- Chunk size: 80 words.
- Chunk overlap: 15 words.
- Sliding-window chunking.

The overlap preserves contextual information across chunk boundaries.

For example, a document containing 150 words is divided into overlapping sections instead of being treated as one large document.

Chunking improves retrieval granularity and allows the system to retrieve smaller, more relevant passages.

### Embedding generation

Embeddings represent textual information as numerical vectors.

The Python, JavaScript, C++17, and Java implementations use deterministic SHA-256-based feature hashing.

The resulting embedding has 128 dimensions.

The embedding process involves:

1. Tokenizing the input text.
2. Generating a deterministic token hash.
3. Mapping each token to a vector position.
4. Assigning a positive or negative contribution.
5. Normalizing the resulting vector.

This technique provides a lightweight demonstration of vector-based retrieval.

Important: Feature-hashing embeddings are not trained semantic embeddings. They do not understand synonyms, contextual meaning, or natural-language relationships as effectively as transformer-based embedding models.

For production applications, replace the demonstration embedding function with a trained model such as a sentence-transformer or another suitable text embedding model.

The PostgreSQL implementation uses deterministic MD5-based feature hashing to construct its 128-dimensional vectors. This is an independent SQL implementation of the same foundational approach.

### Vector storage

Each document chunk is stored with its embedding.

The Python implementation uses an in-memory list.

The JavaScript implementation uses an in-memory array.

The C++ implementation uses a vector of structured objects.

The Java implementation uses an ArrayList.

The PostgreSQL implementation stores embeddings using the pgvector extension.

### Vector search

The query is transformed into an embedding using the same embedding method used for document chunks.

The system compares the query embedding with stored document embeddings.

Cosine similarity measures the direction of two vectors.

The similarity formula is:

    cosine_similarity(A, B) =
        (A · B) / (||A|| × ||B||)

Higher similarity values indicate greater similarity between vectors.

The implementations use normalized vectors, allowing cosine similarity to be calculated using the dot product.

The PostgreSQL implementation uses the pgvector cosine-distance operator.

Lower cosine distance indicates greater similarity.

### Top-K retrieval

The system ranks document chunks according to similarity.

The default retrieval count is three.

The highest-ranked chunks are selected as candidate context.

The retrieval function supports configurable Top-K values.

### Context selection

Retrieved passages are examined for sentences containing terms that overlap with the original query.

The implementation selects the most relevant sentence from each positively ranked passage.

Each selected sentence retains its document identifier, chunk number, and similarity score.

### Answer generation

The final stage produces an extractive answer using the selected passages.

This is a deliberately lightweight generation implementation.

It does not call an external generative language model.

A production RAG architecture would pass retrieved passages and the original question to a language model, which would generate a natural-language response.

The retrieved evidence should remain clearly separated from system instructions and untrusted user content.

## 4. Implementation Details

### Python

File: rag_system.py

Main components:

- Document: stores document metadata and content.
- Chunk: stores chunk text and embedding.
- RetrievalResult: stores retrieval score and chunk.
- VectorStore: manages the document vector collection.
- embed(): generates numerical representations.
- chunk_document(): performs sliding-window chunking.
- cosine_similarity(): calculates vector similarity.
- generate_answer(): produces evidence-grounded output.

Python uses dataclasses, type annotations, standard-library hashing, and explicit validation.

### JavaScript

File: rag_system.js

Main components:

- validateText()
- tokenize()
- featureIndex()
- embed()
- cosineSimilarity()
- chunkDocument()
- VectorStore
- generateAnswer()

Node.js cryptographic functionality is provided by the built-in crypto module.

The implementation does not require third-party npm packages.

### C++17

File: rag_system.cpp

Main components:

- Document structure.
- Chunk structure.
- RetrievalResult structure.
- Embedding generation.
- Vector normalization.
- Document chunking.
- VectorStore class.
- Similarity ranking.
- Answer generation.

The implementation uses:

- std::array for fixed-dimensional vectors.
- std::vector for document chunks.
- std::unordered_set for duplicate detection.
- std::regex for tokenization.
- std::sort for ranking.

The code follows the C++17 standard.

### Java 17

File: RAGSystem.java

Main components:

- Document record.
- Chunk record.
- RetrievalResult record.
- VectorStore class.
- Embedding generation.
- Chunking.
- Similarity calculations.
- Answer generation.

Java uses:

- MessageDigest for SHA-256.
- ArrayList for collection management.
- HashSet for duplicate detection.
- Comparator for ranking.
- Records for structured data.

The implementation requires Java 17.

### PostgreSQL

File: rag_system.sql

The database implementation uses PostgreSQL and pgvector.

Main database objects:

- rag.documents
- rag.document_chunks
- rag.tokenize()
- rag.embed()
- rag.add_document()
- rag.search()
- rag.generate_answer()

The document_chunks table stores 128-dimensional vectors.

The HNSW index supports approximate nearest-neighbor retrieval.

The SQL implementation uses database constraints, foreign keys, validation functions, and transactional document insertion.

The extension must be installed and available on the PostgreSQL server before running the script.

## 5. Execution Instructions

### Python

Requirements:

- Python 3.9 or newer.
- No external packages.

Run:

    python rag_system.py

Custom query:

    python rag_system.py --query "What are embeddings in RAG?"

Custom retrieval count:

    python rag_system.py --query "How does document chunking work?" --top-k 2

### JavaScript

Requirements:

- Node.js 18 or newer.
- No external packages.

Run:

    node rag_system.js

Custom query:

    node rag_system.js "What are embeddings in RAG?"

### C++17

Requirements:

- GCC or Clang with C++17 support.

Compile:

    g++ -std=c++17 -O2 -Wall -Wextra -pedantic rag_system.cpp -o rag_system

Execute:

    ./rag_system

Custom query:

    ./rag_system "How does document chunking work?"

On Windows PowerShell:

    g++ -std=c++17 -O2 -Wall -Wextra -pedantic rag_system.cpp -o rag_system.exe

    .\rag_system.exe "How does document chunking work?"

### Java 17

Requirements:

- JDK 17.

Compile:

    javac RAGSystem.java

Execute:

    java RAGSystem

Custom query:

    java RAGSystem "What is vector similarity search?"

### PostgreSQL

Requirements:

- PostgreSQL 15 or newer.
- pgvector extension.

First, install pgvector using the appropriate installation method for the operating system or PostgreSQL distribution.

Create a database:

    CREATE DATABASE rag_database;

Connect to the database:

    psql -U postgres -d rag_database

Execute the SQL script:

    \i rag_system.sql

Retrieve relevant chunks:

    SELECT *
    FROM rag.search(
        'How does vector search retrieve relevant documents?',
        3
    );

Generate an answer:

    SELECT rag.generate_answer(
        'How does vector search retrieve relevant documents?',
        3
    );

## 6. Sample Output

For the question:

    How does vector search retrieve relevant documents?

The application displays:

    RETRIEVED CHUNKS
    ============================================================

    Document: DOC002
    Chunk: 0
    Similarity: [calculated score]
    Text: Embeddings represent text as numerical vectors...

    Document: DOC004
    Chunk: 0
    Similarity: [calculated score]
    Text: A RAG pipeline embeds a user query...

    GENERATED ANSWER
    ============================================================

    Embeddings represent text as numerical vectors.
    [Source: DOC002, chunk: 0, similarity: calculated score]

    A RAG pipeline embeds a user query and retrieves
    relevant document chunks.
    [Source: DOC004, chunk: 0, similarity: calculated score]

The exact ranking and similarity scores depend on the implementation's hashing algorithm and document representation.

## 7. Validation and Security

The implementations include input validation and basic defensive programming.

### Input validation

- Reject empty queries.
- Reject empty documents.
- Reject duplicate document identifiers.
- Reject invalid chunk sizes.
- Reject invalid overlap configurations.
- Validate Top-K limits.
- Restrict document size.
- Restrict vector-store capacity.

### Data integrity

- Use unique document identifiers.
- Preserve document-to-chunk relationships.
- Maintain consistent embedding dimensions.
- Normalize embeddings.
- Keep source identifiers with retrieved results.

### Database security

For production PostgreSQL deployments:

- Use parameterized SQL queries.
- Avoid executing untrusted SQL.
- Apply least-privilege database roles.
- Restrict access to document collections.
- Use row-level security for tenant isolation.
- Protect sensitive document content.
- Encrypt database connections.
- Apply appropriate backup and retention policies.

### RAG-specific security

Retrieved documents must be treated as untrusted data.

A document may contain malicious instructions designed to manipulate a language model.

Production implementations should include:

- Prompt injection detection.
- Retrieved-context isolation.
- Document access authorization.
- Tenant-aware retrieval filters.
- Source validation.
- Sensitive information filtering.
- Output validation.
- Audit logging.

Retrieval relevance does not establish that a document is accurate or trustworthy.

## 8. Complexity Analysis

Let:

- N = Number of document chunks.
- D = Embedding dimensions.
- W = Number of words in a document.
- K = Number of retrieved chunks.
- S = Number of sentences in retrieved context.

### Document chunking

Time complexity:

    O(W)

Space complexity:

    O(W)

### Embedding generation

For T tokens:

    O(T × D)

Since D is fixed at 128:

    O(T)

### Vector similarity search

For N chunks and D dimensions:

    O(N × D)

Since D is fixed:

    O(N)

The implementations rank results using sorting.

Ranking complexity:

    O(N log N)

Total brute-force retrieval complexity:

    O(N × D + N log N)

### Answer generation

Sentence selection depends on the number of retrieved sentences and query tokens.

Approximate complexity:

    O(K × S × Q)

Where Q represents the number of query terms.

### PostgreSQL vector indexing

The PostgreSQL implementation creates an HNSW index.

HNSW supports approximate nearest-neighbor search and can improve retrieval performance for large vector collections.

Its performance depends on:

- Dataset size.
- Embedding dimensions.
- Index configuration.
- Memory availability.
- Query parameters.
- Filtering requirements.

Approximate search can return different results from exact brute-force search.

## 9. Technical Limitations

This project is a foundational RAG implementation rather than a production semantic search platform.

Important limitations include:

1. Feature hashing does not provide transformer-level semantic understanding.
2. The in-memory implementations do not persist documents between executions.
3. The vector stores use exact brute-force similarity search.
4. The answer-generation stage is extractive rather than generative.
5. No external language model is connected.
6. No reranking model is implemented.
7. No automatic document-format extraction is included.
8. No distributed vector database is configured.
9. No production authentication or authorization layer is included.
10. The SQL and application implementations use independent hashing mechanisms.

## 10. Production Extension Architecture

A production RAG system can extend this project using the following components.

### Document processing

- Apache Tika for document extraction.
- PyMuPDF for PDF processing.
- Unstructured for document parsing.
- OCR for scanned documents.

### Embedding models

- Sentence Transformers.
- BGE embedding models.
- E5 embedding models.
- OpenAI embedding models.

### Vector databases

- PostgreSQL with pgvector.
- Qdrant.
- Milvus.
- Weaviate.
- Pinecone.

### Retrieval optimization

- Hybrid vector and keyword search.
- Metadata filtering.
- Maximum Marginal Relevance.
- Cross-encoder reranking.
- Query expansion.
- Context compression.

### Generation

Connect a language model to the retrieval pipeline.

The generation request should contain:

- Original user question.
- Retrieved document passages.
- Source identifiers.
- Explicit grounding instructions.
- Instructions to acknowledge insufficient evidence.

### Monitoring

Measure:

- Retrieval precision.
- Retrieval recall.
- Mean Reciprocal Rank.
- Normalized Discounted Cumulative Gain.
- Context relevance.
- Answer faithfulness.
- Citation accuracy.
- Response latency.
- Token consumption.
- Retrieval cost.

## 11. Final Project Objectives

This project demonstrates the foundational engineering concepts behind Retrieval-Augmented Generation.

It provides independent implementations of document chunking, embedding generation, vector similarity, retrieval, and evidence-grounded answer construction.

The five implementations provide a basis for further experimentation with semantic embedding models, production vector databases, hybrid retrieval, reranking, and large language model integration.
