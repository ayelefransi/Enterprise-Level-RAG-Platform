# Next-Level RAG Platform
<img width="1536" height="1024" alt="ChatGPT Image Aug 11, 2026, 04_57_11 PM" src="https://github.com/user-attachments/assets/03c7c167-60ec-409e-a08b-da7152706b3c" />

A production-grade, fully-transparent Retrieval-Augmented Generation (RAG) system built to solve the most common failure modes of "naive RAG". It features an advanced modular pipeline, a glassmorphism UI, and a pipeline trace visualizer that shows you exactly what happens under the hood.

##  Key Features

- **Pipeline Trace UI**: Every response comes with an interactive trace. See exactly which chunks were retrieved, how they were reranked, which ones were dropped for diversity, and how many tokens were saved through compression.
- **Advanced Retrieval**: Hybrid search combining dense vector embeddings (ChromaDB) with sparse lexical search (BM25), merged via Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking**: Re-orders retrieved candidates based on true relevance rather than just semantic similarity.
- **MMR Diversity Filter**: Drops near-duplicate context chunks to maximize the information density sent to the LLM.
- **Groundedness Checking**: Evaluates the LLM's response against the retrieved context to flag potential hallucinations.
- **Document Management**: Drag-and-drop document upload with automatic parsing, layout-aware chunking, and embedded chunk inspection.
- **Evaluation Dashboard**: Built-in Q&A regression tracking to monitor Faithfulness, Relevance, Recall, and Groundedness metrics.
- **Multi-Provider Routing**: Seamlessly switch between free-tier APIs (Gemini, Groq, OpenRouter, HuggingFace).

---

##  How the RAG System Works

Most RAG implementations rely on a naive approach: *chunk text -> embed -> top-k cosine similarity -> prompt LLM -> answer*. This breaks down quickly in production. 

This platform uses a multi-stage, modular pipeline:

### 1. Ingestion & Chunking
When a document (PDF, DOCX, HTML, MD, etc.) is uploaded, the parser extracts text while maintaining layout metadata (like headers, tables, and page numbers). The chunker then splits the text semantically, maintaining parent-child relationships so that smaller retrieved chunks can be expanded into their larger context if needed.

### 2. Hybrid Retrieval (Dense + Sparse)
To ensure we don't miss keyword matches while still understanding semantic meaning, the system queries two indexes:
- **ChromaDB**: For semantic/dense similarity (Vector search).
- **BM25**: For exact keyword matching (Sparse search).
The results are merged using **Reciprocal Rank Fusion (RRF)** to get the best of both worlds.

### 3. Cross-Encoder Reranking
Top-K vector search is notoriously imprecise. The hybrid results are passed through a Cross-Encoder model. Unlike Bi-Encoders used for fast retrieval, Cross-Encoders process the question and the chunk together to provide a highly accurate relevance score, reordering the top results.

### 4. Maximal Marginal Relevance (MMR)
If multiple chunks say the same thing, sending them all to the LLM wastes token limits. The MMR stage filters the reranked chunks, balancing relevance with diversity. If a chunk is too similar to one already selected, it is dropped.

### 5. Context Compression
Even after filtering, chunks contain boilerplate. The compressor extracts only the specific sentences within the chunks that directly address the user's query, significantly reducing the token payload and focusing the LLM's attention.

### 6. Grounded Generation & Citation
The compressed context is fed to the LLM alongside the user's query. The generator relies heavily on the provided context to construct its answer, embedding inline citations (e.g. `[1]`, `[2]`). In the UI, these citations are rendered as hoverable chips showing the exact source document and page number.

### 7. Groundedness Checking (Post-Generation)
As a final step, an NLI (Natural Language Inference) model analyzes the generated answer against the provided context to ensure every claim is fully supported (entailed) by the source documents, flagging unsupported sentences.

---

##  Architecture

```mermaid
graph TD
    User([User Client]) -->|Query| API[FastAPI Backend]
    
    subgraph Ingestion Pipeline
        Doc([Document]) --> Parser[Layout-Aware Parser]
        Parser --> Chunker[Semantic Chunker]
        Chunker -->|Dense Embeddings| VectorDB[(ChromaDB)]
        Chunker -->|Sparse Tokens| BM25[(BM25 Index)]
    end
    
    subgraph Retrieval Pipeline
        API --> Retriever[Hybrid Retriever]
        Retriever -->|Vector Search| VectorDB
        Retriever -->|Keyword Search| BM25
        VectorDB --> RRF[Reciprocal Rank Fusion]
        BM25 --> RRF
        RRF --> Reranker[Cross-Encoder Reranker]
        Reranker --> MMR[MMR Diversity Filter]
        MMR --> Compressor[Context Compressor]
        Compressor --> Generator[LLM Generator]
        Generator --> Grounder[Groundedness Checker]
    end
    
    Grounder -->|Response + Pipeline Trace| User
```

- **Backend**: Python, FastAPI, Uvicorn, ChromaDB, PyMuPDF, Rank-BM25.
- **Frontend**: React 19, TypeScript, Vite, Zustand (State Management), Framer Motion (Animations).
- **Styling**: Vanilla CSS utilizing modern CSS variables and a premium glassmorphism aesthetic.

---

##  Setup & Installation

Ensure you have Node.js and Python 3.9+ installed.

### 1. Install Dependencies

You can install all dependencies from the root directory:
```bash
npm run install:all
```
*(This installs frontend NPM packages and backend PIP packages.)*

### 2. Start the Application

Run both the frontend and backend development servers concurrently:
```bash
npm run dev
```

- **Frontend**: Available at `http://localhost:3000`
- **Backend API**: Available at `http://localhost:8000`

### 3. Add API Keys
Once the app is running, open the UI, navigate to the **Settings** tab, and enter your free-tier API keys (e.g., Google Gemini, Groq, OpenRouter) to enable generation.
