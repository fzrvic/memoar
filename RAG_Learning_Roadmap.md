# RAG Learning Roadmap: 10 Hands-On Mini-Projects

A progressive, project-based roadmap for learning **Retrieval-Augmented Generation (RAG)** from core foundations to advanced agentic, graph, and multimodal architectures.

---

## Tier 1: Core Foundations

### 1\. Naive (Basic) RAG — *\[In Progress: `01-naive-rag`\]*

- **Concepts:** Document loading, fixed-size/overlapping chunking, embeddings, vector similarity (cosine), and grounded prompt injection.  
- **Mini-Project:** *Personal Notes & Runbook Q\&A Bot* — Index a folder of Markdown notes and answer questions with source citations.  
- **Key Takeaway:** Learn why fixed character chunking and pure keyword/TF-IDF matching fail (broken boundaries, vocabulary mismatch).

### 2\. Hybrid Search \+ Reranking RAG

- **Concepts:** Combining dense vector search (semantic meaning) with sparse BM25 search (exact keywords) via Reciprocal Rank Fusion (RRF), plus a cross-encoder reranker to boost top-k precision.  
- **Mini-Project:** *API & Error-Code Docs Assistant* — Search technical docs where exact flags, error codes, and synonyms all matter.

### 3\. Conversational RAG

- **Concepts:** Multi-turn chat history management, standalone query rewriting (resolving pronouns like *"How does it handle timeouts?"*), and sliding-window memory.  
- **Mini-Project:** *Interactive Study Tutor* — A multi-turn Q\&A bot over a textbook chapter or lecture notes that handles follow-up questions.

---

## Tier 2: Smarter Retrieval & Indexing

### 4\. Query-Transformation RAG (Multi-Query, HyDE, Decomposition)

- **Concepts:** Rewriting vague prompts before retrieval—generating multiple query variations, **HyDE** (Hypothetical Document Embeddings), and breaking complex questions into sub-questions.  
- **Mini-Project:** *Research Paper Explorer* — Ask broad or multi-part questions across a small collection of arXiv PDFs.

### 5\. Metadata-Filtered / Self-Query RAG

- **Concepts:** Having the LLM extract structured filters (dates, categories, authors, numeric ranges) from natural language and apply them alongside vector search.  
- **Mini-Project:** *Recipe or Expense Assistant* — Answer queries like *"Show vegan pasta recipes under 30 minutes"* or *"Travel receipts over \$50 from last month."*

### 6\. Hierarchical / Contextual RAG (Small-to-Big, Parent-Document, RAPTOR)

- **Concepts:** Indexing small chunks (or contextualized chunks with document-level summaries prepended) for accurate matching while passing larger parent sections to the LLM so context isn't cut off.  
- **Mini-Project:** *Long Policy / Handbook Assistant* — Answer both pinpoint lookups and broad chapter-level questions over a long manual.

---

## Tier 3: Adaptive, Reasoning & Multimodal RAG

### 7\. Corrective RAG (CRAG) & Self-RAG

- **Concepts:** Grading retrieved chunks for relevance before generating, rewriting the query or falling back to web search when retrieval is weak, and checking generated answers for grounding/hallucinations.  
- **Mini-Project:** *Self-Checking Tech Assistant* — Searches a local knowledge base first, grades relevance, and falls back to web search if local docs are missing or outdated.

### 8\. Agentic RAG

- **Concepts:** Giving an LLM agent multiple retrieval tools (vector search, SQL/structured lookup, web search) so it decides *when* to retrieve, *which* source to use, and *how many* search steps to take.  
- **Mini-Project:** *Multi-Source Project Assistant* — An agent that routes and combines queries across docs (vector DB), structured tables (SQLite), and issue logs (JSON).

### 9\. GraphRAG (Knowledge Graph \+ Vector RAG)

- **Concepts:** Extracting entities and relationships into a graph (e.g., NetworkX or Neo4j) to answer multi-hop relational questions and global corpus-wide themes.  
- **Mini-Project:** *Novel / Wiki Relationship Explorer* — Answer questions like *"How are Character A and Organization B connected across the story?"*

### 10\. Multimodal RAG

- **Concepts:** Indexing and retrieving across text, tables, charts, and images using multimodal embeddings (e.g., CLIP, ColPali) or image summarization \+ vision LLMs.  
- **Mini-Project:** *Slide Deck / Report Q\&A* — Search and answer questions over PDFs packed with charts, screenshots, and tables.

---

## Cross-Cutting Bonus: RAG Evaluation Harness

- **Concepts:** Measuring **retrieval recall**, **faithfulness**, and **answer relevance** (LLM-as-a-judge or RAGAS) on a fixed 15–20 question benchmark.  
- **Goal:** Re-run the same test suite as you progress from Project 1 → 10 to see *when* an advanced technique actually improves quality.