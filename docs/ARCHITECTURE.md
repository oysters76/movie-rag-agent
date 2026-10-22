# Production RAG & Tool-Calling Agent: A Complete Guide

A deep-dive walkthrough of this project's architecture — from first principles to production patterns. By the end, you will understand how Retrieval-Augmented Generation (RAG) and tool-calling agents work, not just in theory but through a real, running codebase.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [The Big Picture: System Architecture](#2-the-big-picture-system-architecture)
3. [Foundations: The Database Layer](#3-foundations-the-database-layer)
4. [The Document Ingestion Pipeline](#4-the-document-ingestion-pipeline)
5. [The Agent: How the LLM Thinks and Acts](#5-the-agent-how-the-llm-thinks-and-acts)
6. [The Agent Pipeline: Node by Node](#6-the-agent-pipeline-node-by-node)
7. [The Tools: What the Agent Can Do](#7-the-tools-what-the-agent-can-do)
8. [RAG Retrieval: The Complete Flow](#8-rag-retrieval-the-complete-flow)
9. [Conversation Persistence](#9-conversation-persistence)
10. [Authentication and Security](#10-authentication-and-security)
11. [The API Layer](#11-the-api-layer)
12. [Testing: The 5-Layer Pyramid](#12-testing-the-5-layer-pyramid)
13. [Configuration Reference](#13-configuration-reference)
14. [Putting It All Together](#14-putting-it-all-together)

---

## 1. Introduction

### What is this project?

This is a **movie recommendation assistant** — a chatbot that can:

- Search a database of ~5,000 movies and recommend films based on your preferences
- Accept **your own documents** (PDFs, text files, markdown) and answer questions about them
- Remember your conversation history across multiple messages
- Verify its own answers against source material and provide citations

Under the hood, it combines two powerful patterns from modern AI engineering:

1. **RAG (Retrieval-Augmented Generation)** — instead of relying only on what the LLM "knows" from training, we fetch relevant information from a database and feed it to the LLM at query time. This means the LLM's answers are grounded in real data, not hallucinated from memory.

2. **Tool-Calling Agents** — instead of a simple "question in, answer out" chatbot, the LLM can decide to *use tools*. It can search the movie database, look up specific movie details, or query your uploaded documents. It reasons about what tool to use, reads the result, and then formulates its answer.

### What you will learn

This guide walks you through every layer of the system:

- How documents get uploaded, split into chunks, converted to mathematical vectors, and stored
- How the LLM agent decides what to do (the "ReAct" pattern: Reason, then Act)
- How vector similarity search works (finding text that *means* similar things)
- How reranking improves search quality using a second, more precise model
- How fact-checking catches hallucinations and produces citations
- How conversations persist across multiple requests
- How all of this gets tested, from unit tests to LLM-as-judge evaluations

### Prerequisites

You will get the most out of this guide if you have a basic understanding of:

- **Python** (async/await, decorators, type hints)
- **SQL** (SELECT, JOIN, WHERE, indexes)
- **HTTP APIs** (POST/GET, JSON request/response, status codes)
- **Docker** (containers, volumes, compose)

No prior knowledge of LLMs, RAG, or vector databases is needed — we will explain everything from scratch.

---

## 2. The Big Picture: System Architecture

Here is what the entire system looks like at a high level:

```
                                    ┌──────────────────────────────────────┐
                                    │         Agent Graph (LangGraph)      │
                                    │                                      │
 ┌──────┐    ┌──────────┐          │  ┌────────────┐   ┌──────────────┐  │
 │      │    │          │  message  │  │   Input    │──▶│    Query     │  │
 │ User │───▶│ FastAPI  │─────────▶│  │   Guard    │   │  Processor   │  │
 │      │    │  (API)   │          │  └────────────┘   └──────┬───────┘  │
 └──────┘    └──────────┘          │                          │          │
                  ▲                │                  ┌───────▼───────┐  │
                  │                │                  │  Agent Node   │  │
                  │   response     │                  │  (LLM + Tools)│  │
                  │                │                  └──┬─────────┬──┘  │
                  │                │          tool call  │         │ done│
                  │                │                ┌────▼───┐     │     │
                  │                │                │  Tool  │     │     │
                  │                │                │  Node  │     │     │
                  │                │                └────┬───┘     │     │
                  │                │                     │         │     │
                  │                │                ┌────▼───┐     │     │
                  │                │                │Reranker│     │     │
                  │                │                └────┬───┘     │     │
                  │                │                     │ loop    │     │
                  │                │                     └─────────┘     │
                  │                │                           │         │
                  │                │                  ┌────────▼──────┐  │
                  │                │                  │  Fact Checker  │  │
                  │                │                  └────────┬──────┘  │
                  │                └──────────────────────────│─────────┘
                  │                                           │
                  └───────────────────────────────────────────┘

                            ┌─────────────────────┐
                            │    PostgreSQL +      │
                            │     pgvector         │
                            │  ┌───────────────┐   │
                            │  │ movies (SQL)  │   │
                            │  │ document_     │   │
                            │  │   chunks      │   │
                            │  │   (vectors)   │   │
                            │  │ checkpoints   │   │
                            │  └───────────────┘   │
                            └─────────────────────┘
```

### The Five Docker Services

The project runs as five containers orchestrated by Docker Compose (defined in `compose.yaml`):

| Service   | What it does                                                                                                   |
|-----------|----------------------------------------------------------------------------------------------------------------|
| **db**    | PostgreSQL 16 with the pgvector extension. Stores movies, user data, document chunks with embeddings, and conversation checkpoints. |
| **migrate** | A one-shot container that runs database migrations (Alembic) and exits. Creates all tables and seeds movie data. |
| **redis** | Redis 7. Acts as the message broker for the background task queue.                                              |
| **api**   | The FastAPI application server. Handles HTTP requests, runs the agent graph, serves the chat and document APIs.  |
| **worker** | The arq background worker. Processes document uploads asynchronously (parsing, chunking, embedding).            |
| **web**   | A React frontend served through Nginx. Reverse-proxies API calls to the backend.                                |

### Key Files Map

Here is where everything lives in the codebase:

```
api/
├── app/
│   ├── main.py                    # FastAPI app, lifespan, middleware
│   ├── worker.py                  # Background task worker (arq)
│   ├── core/
│   │   ├── config.py              # All settings (env-driven)
│   │   ├── security.py            # JWT + bcrypt
│   │   └── dependencies.py        # Auth dependency (get_current_user)
│   ├── db/
│   │   ├── models.py              # User, Document, DocumentChunk (ORM)
│   │   └── session.py             # Async DB engine + session factory
│   ├── api/v1/routes/
│   │   ├── chat.py                # POST /message — the main chat endpoint
│   │   ├── documents.py           # Upload, list, get, delete documents
│   │   ├── auth.py                # Register + login
│   │   └── health.py              # Liveness + readiness probes
│   ├── agent/
│   │   ├── graph.py               # The LangGraph agent pipeline
│   │   ├── state.py               # Agent state (messages, chunks, citations)
│   │   ├── models.py              # LLM factory (Google or OpenAI)
│   │   ├── schemas.py             # Pydantic models for structured LLM output
│   │   ├── nodes_legacy.py        # Agent node, input guard, routing logic
│   │   ├── prompt_loader.py       # YAML + Jinja2 template system
│   │   ├── nodes/
│   │   │   ├── query_processor.py # Query expansion for better retrieval
│   │   │   ├── reranker.py        # Cross-encoder reranking (FlashRank)
│   │   │   └── fact_checker.py    # Hallucination detection + citations
│   │   ├── tools/
│   │   │   ├── search.py          # Movie keyword + rating search tools
│   │   │   ├── details.py         # Movie details tool
│   │   │   └── rag.py             # Document vector search tool
│   │   └── prompts/               # YAML prompt templates
│   │       ├── movie_assistant.yaml
│   │       ├── input_guard.yaml
│   │       ├── toxicity_check.yaml
│   │       ├── query_processor.yaml
│   │       └── rag_fact_check.yaml
│   └── services/
│       ├── ingestion.py           # Orchestrates the full ingestion pipeline
│       ├── parser.py              # PDF + text file parsing
│       ├── chunker.py             # Text splitting with metadata
│       ├── embeddings.py          # Embedding model (OpenAI / Google)
│       └── storage.py             # File I/O for uploads
└── tests/                         # 5-layer test pyramid
```

---

## 3. Foundations: The Database Layer

### Why PostgreSQL + pgvector?

Many RAG tutorials use a standalone vector database like Pinecone or Weaviate. This project takes a different approach: it uses **PostgreSQL with the pgvector extension**.

Why? Because PostgreSQL is already here for the relational data (users, documents, movies). Adding pgvector lets us store and query vectors in the same database, which means:

- **One database to manage** instead of two
- **Joins work** — you can join vector search results with relational data (e.g., get the filename for a matching chunk) in a single query
- **Transactions work** — if ingestion fails halfway, everything rolls back cleanly
- **Simpler operations** — one backup, one connection pool, one set of credentials

The tradeoff is that a dedicated vector database might offer better performance at very large scale (billions of vectors). For most applications, pgvector is more than sufficient.

### What pgvector adds

The pgvector extension adds a `vector` data type to PostgreSQL. A vector is just a list of numbers — like `[0.12, -0.45, 0.78, ...]`. These numbers represent the *meaning* of a piece of text in a mathematical space.

pgvector also adds operators for comparing vectors:

| Operator | What it measures    | Meaning                                         |
|----------|---------------------|-------------------------------------------------|
| `<->`    | L2 distance         | How far apart two points are (Euclidean)        |
| `<=>`    | Cosine distance     | How different the *directions* are (0 = same)   |
| `<#>`    | Inner product       | Dot product (related to cosine for unit vectors)|

This project uses **cosine distance** (`<=>`), which measures how similar two vectors' *directions* are, regardless of their magnitude. Two chunks about the same topic will point in roughly the same direction even if one is longer than the other.

### The Data Model

Here are the main tables (defined in `api/app/db/models.py`):

**`users`** — Registered users who can upload documents.

| Column          | Type         | Purpose                       |
|-----------------|--------------|-------------------------------|
| id              | UUID (PK)    | Unique identifier             |
| email           | String(320)  | Login credential (unique)     |
| hashed_password | Text         | bcrypt-hashed password        |
| created_at      | DateTime     | When the account was created  |

**`documents`** — Metadata about uploaded files.

| Column        | Type        | Purpose                                  |
|---------------|-------------|------------------------------------------|
| id            | UUID (PK)   | Unique identifier                        |
| user_id       | UUID (FK)   | Owner of this document                   |
| filename      | Text        | Original filename                        |
| content_type  | String(128) | MIME type (application/pdf, text/plain)   |
| size_bytes    | BigInteger  | File size                                |
| status        | String(20)  | pending → processing → ready / failed    |
| chunk_count   | Integer     | Number of chunks after processing        |
| error_message | Text        | What went wrong (if status = failed)     |
| created_at    | DateTime    | Upload timestamp                         |

**`document_chunks`** — The actual searchable pieces of text, with their vector embeddings.

| Column      | Type           | Purpose                                     |
|-------------|----------------|---------------------------------------------|
| id          | UUID (PK)      | Unique identifier                           |
| document_id | UUID (FK)      | Which document this chunk belongs to        |
| user_id     | UUID (FK)      | Owner (denormalized for fast filtering)     |
| chunk_index | Integer        | Position in the original document           |
| content     | Text           | The actual text of this chunk               |
| token_count | Integer        | Estimated token count (chars / 4)           |
| embedding   | Vector(1536)   | The mathematical representation of meaning  |
| metadata    | JSONB          | Page number, section header                 |

**`movies`** — The shared movie database (4,803 rows, seeded from CSV).

This table is defined in raw SQL in the migration (not as an ORM model) and includes fields like title, overview, genres, vote_average, cast, director, etc.

### The HNSW Index

When you have thousands (or millions) of vectors and you want to find the ones most similar to a query, comparing every single one would be painfully slow. This is where the **HNSW index** comes in.

HNSW stands for **Hierarchical Navigable Small World**. Think of it like a network of shortcuts:

- Imagine all your document chunks as dots scattered in a high-dimensional space
- HNSW builds a graph of connections between nearby dots
- To find the nearest dots to a query, it starts at a random high-level entry point and greedily hops toward the target, using the graph of connections to skip over vast numbers of irrelevant dots
- It does this across multiple "layers" — coarse connections at the top, fine-grained ones at the bottom

The index is defined with two parameters:

```python
Index(
    "ix_document_chunks_embedding",
    "embedding",
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)
```

- **`m=16`** — Each node connects to 16 neighbors. Higher = more accurate but uses more memory.
- **`ef_construction=64`** — How many candidates to consider when building the graph. Higher = better index quality but slower to build.
- **`vector_cosine_ops`** — Tells pgvector to use cosine distance for this index.

These are sensible defaults for most use cases. You would increase them for very large datasets where you need higher recall.

### Cosine Similarity: An Intuition

Imagine two arrows pointing from the center of a circle:

- If they point in the **same direction**, the cosine similarity is **1.0** (identical meaning)
- If they point at **right angles**, the cosine similarity is **0.0** (unrelated)
- If they point in **opposite directions**, the cosine similarity is **-1.0** (opposite meaning)

In practice, text embeddings almost never have negative cosine similarity — they tend to range from about 0.2 (unrelated) to 0.99 (near-identical text).

In the SQL queries, you will see:

```sql
1 - (dc.embedding <=> :query_vec::vector) AS similarity
```

This converts cosine *distance* (where 0 = identical) to cosine *similarity* (where 1 = identical), which is more intuitive to read.

### Database Migrations

The project uses Alembic for migrations (in `api/migrations/versions/`):

| Migration | What it does |
|-----------|-------------|
| `0001_enable_pgvector.py` | `CREATE EXTENSION IF NOT EXISTS vector` — enables pgvector |
| `0002_seed_movies.py` | Creates the `movies` table and bulk-inserts 4,803 movies from `seeds/movies.csv` |
| `0003_add_rag_tables.py` | Creates `users`, `documents`, `document_chunks` tables with the HNSW vector index |
| `0004_add_checkpoint_tables.py` | Creates `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` for conversation persistence |
| `0005_add_chunk_metadata.py` | Adds a JSONB `metadata` column to `document_chunks` for page numbers and section headers |

---

## 4. The Document Ingestion Pipeline

Before you can ask questions about a document, the system needs to *ingest* it — break it down into searchable pieces and store their mathematical representations. This is the ingestion pipeline:

```
Upload ──▶ Queue ──▶ Parse ──▶ Chunk ──▶ Embed ──▶ Store
  │          │         │         │         │         │
  │          │         │         │         │         └─ DocumentChunk rows
  │          │         │         │         │            with vector embeddings
  │          │         │         │         │
  │          │         │         │         └─ Convert text to 1536-dim vectors
  │          │         │         │
  │          │         │         └─ Split text into ~2000-char pieces
  │          │         │            with 200-char overlap
  │          │         │
  │          │         └─ Extract text from PDF pages
  │          │            or decode text/markdown
  │          │
  │          └─ arq + Redis background job
  │             (user gets instant response)
  │
  └─ POST /api/v1/documents/upload
     (validate, save to disk, create DB record)
```

Let us walk through each step.

### 4.1 Upload and Storage

**File:** `api/app/api/v1/routes/documents.py`

When a user uploads a file, the endpoint does three things:

1. **Validates** the file:
   - Content type must be `application/pdf`, `text/plain`, or `text/markdown`
   - File size must not exceed `max_upload_size_mb` (default: 10 MB)
   - User must be authenticated (JWT Bearer token)

2. **Saves** the raw file bytes to disk at `/app/uploads/{user_id}/{document_id}`

3. **Creates** a `Document` record in PostgreSQL with `status = "pending"` and enqueues a background job

The upload endpoint returns immediately — the user does not wait for the entire parsing, chunking, and embedding process. That happens in the background.

**File:** `api/app/services/storage.py`

This is a simple file I/O module with three functions: `save_upload()`, `read_upload()`, and `delete_upload()`. Files are organized by user ID and document ID on the filesystem.

### 4.2 Background Processing with arq

**File:** `api/app/worker.py`

Why process documents in the background? Because ingestion can take a while — parsing a large PDF, generating embeddings for hundreds of chunks via an API call, writing all those rows to the database. The user should not have to wait for all of that just to get an "upload successful" response.

This project uses **arq**, a lightweight async job queue backed by Redis:

```python
async def process_document(ctx, document_id, user_id):
    await ingest_document(UUID(document_id), UUID(user_id))
```

The worker runs as a separate container (`arq app.worker.WorkerSettings`), picks up jobs from Redis, and processes up to 5 documents concurrently with a 5-minute timeout per job.

If you have used Celery before, arq is similar but simpler — it is async-native and works well with the async database libraries this project uses.

### 4.3 Parsing

**File:** `api/app/services/parser.py`

Parsing turns raw file bytes into structured text. The approach depends on the file type:

- **PDF** (`application/pdf`): Uses the `pypdf` library to extract text from each page. Each page becomes a `ParsedPage` object with a `page_number` and `text`.
- **Text / Markdown**: Simply decodes the bytes as UTF-8 and wraps the entire content in a single `ParsedPage` with `page_number=1`.

```python
@dataclass
class ParsedPage:
    page_number: int
    text: str
```

This is deliberately simple. A production system might add support for Word documents, HTML, spreadsheets, or use OCR for scanned PDFs. But the core interface — "file bytes in, list of pages out" — stays the same.

### 4.4 Chunking

**File:** `api/app/services/chunker.py`

Chunking is one of the most important steps in a RAG pipeline. Here is why:

LLMs have limited context windows, and embedding models work best on focused pieces of text. If you embed an entire 50-page document as one vector, the embedding will be a vague average of everything in the document — it will not match specific questions well.

Instead, we split the document into **chunks** — focused pieces of ~2000 characters each. When a user asks "What was the Q3 revenue?", we can find the specific chunk that talks about Q3 revenue, rather than retrieving the entire document.

**The splitter:**

```python
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)
```

`RecursiveCharacterTextSplitter` is a LangChain utility that tries to split text at natural boundaries. It uses the separator list as a hierarchy:

1. First, try to split on **double newlines** (`\n\n`) — paragraph boundaries
2. If chunks are still too long, split on **single newlines** (`\n`) — line breaks
3. Then try **sentence boundaries** (`. `)
4. Then **word boundaries** (` `)
5. As a last resort, split on **individual characters** (`""`)

The **overlap** of 200 characters means each chunk shares some text with the previous one. This prevents information from being lost at chunk boundaries — if a sentence spans two chunks, both chunks will contain it.

**Metadata extraction:**

Each chunk also gets metadata:

- **Page number**: Which page of the PDF this chunk came from
- **Section header**: Detected via regex — the chunker looks for Markdown headers (`## Section Title`) and ALL-CAPS lines (`QUARTERLY RESULTS`) to tag each chunk with its nearest heading

This metadata is stored in the JSONB `metadata` column and later used in citations (so users know "this answer came from page 3, section 'Quarterly Results'").

**The tradeoffs:**

| Parameter    | Smaller value                | Larger value                    |
|-------------|------------------------------|---------------------------------|
| chunk_size  | More precise retrieval, but may split important context across chunks | Better context per chunk, but vaguer embeddings |
| chunk_overlap | Less redundancy, smaller storage | Better continuity across chunk boundaries |

The values of 2000/200 are a reasonable starting point. You would tune these based on your specific documents and how well retrieval works in practice.

### 4.5 Embedding

**File:** `api/app/services/embeddings.py`

Embedding is the step that turns text into vectors — lists of numbers that capture the *meaning* of the text.

Think of it this way: the embedding model has learned, from billions of examples, that certain words and phrases relate to each other. It maps text into a 1536-dimensional space where:

- "The quarterly revenue was $2.3M" and "Q3 earnings totaled 2.3 million" end up *near each other*
- "The quarterly revenue was $2.3M" and "The weather is sunny today" end up *far apart*

This is what makes semantic search possible — you do not need exact keyword matches, you just need related meaning.

The project uses **OpenAI's `text-embedding-3-small`** by default, which produces 1536-dimensional vectors. It can also use Google's embedding model via configuration.

```python
async def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    return await model.aembed_documents(texts)
```

All chunks from a document are embedded in a single batch API call, which is much faster than embedding them one by one.

### 4.6 Storage and Orchestration

**File:** `api/app/services/ingestion.py`

The `ingest_document()` function orchestrates the full pipeline:

```python
async def ingest_document(document_id: UUID, user_id: UUID) -> None:
    # 1. Mark document as "processing"
    document.status = "processing"

    # 2. Read raw file from disk
    content = await read_upload(user_id, document_id)

    # 3. Parse into pages
    pages = parse_text(content, document.content_type)

    # 4. Split into chunks (with metadata)
    chunks = chunk_text(pages)

    # 5. Embed all chunks in batch
    embeddings = await embed_texts([c["content"] for c in chunks])

    # 6. Store each chunk + embedding as a DocumentChunk row
    for chunk, embedding in zip(chunks, embeddings):
        db.add(DocumentChunk(
            document_id=document.id,
            user_id=document.user_id,
            chunk_index=chunk["chunk_index"],
            content=chunk["content"],
            token_count=chunk["token_count"],
            embedding=embedding,
            metadata_=chunk.get("metadata"),
        ))

    # 7. Mark document as "ready"
    document.status = "ready"
    document.chunk_count = len(chunks)
```

If anything goes wrong at any step, the entire transaction rolls back, and the document status is set to `"failed"` with an error message. This means you never end up with a half-processed document — either all chunks are stored, or none are.

---

## 5. The Agent: How the LLM Thinks and Acts

Now we come to the heart of the system: the **agent**. This is the component that takes a user's question, decides what to do, and produces an answer.

### What is a Tool-Calling Agent?

A regular chatbot takes a question and returns an answer. A **tool-calling agent** is different: it can *use tools*. When the LLM receives a question, it does not just generate text — it can also generate **tool calls**, which are structured requests to execute a specific function with specific arguments.

Here is the key insight: **the LLM does not execute the tools itself**. It just *decides* which tools to call and with what arguments. The application framework (LangGraph, in our case) executes the tool and feeds the result back to the LLM. Then the LLM can decide to call another tool or write a final answer.

This is called the **ReAct pattern** (Reason + Act):

1. **Reason**: The LLM thinks about the user's question and what information it needs
2. **Act**: It calls a tool to get that information
3. **Observe**: It reads the tool's result
4. **Repeat**: It decides whether to call another tool or write a final answer

For example, if you ask "What are some good sci-fi movies from the 2010s?", the agent might:

1. Think: "I need to search the movie database for sci-fi movies from the 2010s"
2. Call: `search_movies_by_keyword(query="sci-fi", genre="Science Fiction")`
3. Read the results: "[ID:123] Interstellar (2014) — 8.6/10 | Science Fiction, Drama..."
4. Think: "I have enough information to answer"
5. Write: "Here are some great sci-fi movies from the 2010s: Interstellar (2014)..."

### 5.1 The Agent State

**File:** `api/app/agent/state.py`

Every time the agent processes a message, it works with a **state** — a bundle of data that flows through the pipeline. Think of it as the agent's scratchpad.

```python
class AgentState(MessagesState):
    expanded_queries: list[str]            # Rewritten queries for better retrieval
    retrieved_chunks: list[RetrievedChunk] # Document chunks found by vector search
    citations: list[Citation]              # Verified citations with source references
    fact_check_passed: bool                # Whether all claims were verified
```

The base `MessagesState` (from LangGraph) provides a `messages` list — the full conversation history. On top of that, we add four fields that carry RAG-specific data through the pipeline:

- **`expanded_queries`** — When the user asks about their documents, the query processor rewrites their question into multiple search queries for better coverage
- **`retrieved_chunks`** — The document chunks found by vector search, each with its text, source file, page number, and similarity score
- **`citations`** — After the fact checker verifies claims, it produces structured citations linking each claim to its source chunk
- **`fact_check_passed`** — A boolean flag indicating whether all claims in the response are supported by sources

### 5.2 The Agent Graph

**File:** `api/app/agent/graph.py`

The agent is not a single function — it is a **graph of nodes** connected by edges. Each node does one thing, and the edges define the flow between them. This is built using **LangGraph**, a framework for building stateful, multi-step AI applications.

```python
_builder = StateGraph(AgentState)

# Add nodes (each is a function that transforms the state)
_builder.add_node("input_guard", input_guard)
_builder.add_node("query_processor", query_processor)
_builder.add_node("agent", agent_node)
_builder.add_node("tools", ToolNode(all_tools))
_builder.add_node("reranker", reranker)
_builder.add_node("fact_checker", fact_checker)

# Wire them together
_builder.add_edge(START, "input_guard")
_builder.add_conditional_edges("input_guard", after_input_guard, ...)
_builder.add_edge("query_processor", "agent")
_builder.add_conditional_edges("agent", should_continue, ...)
_builder.add_edge("tools", "reranker")
_builder.add_edge("reranker", "agent")
_builder.add_edge("fact_checker", END)
```

Here is the flow:

```
START ──▶ input_guard ──▶ query_processor ──▶ agent ──┐
               │                              ▲       │
               │ (rejected)                   │       │ (tool call)
               ▼                              │       ▼
              END                             │     tools
                                              │       │
                                              │       ▼
                                              │    reranker
                                              │       │
                                              └───────┘
                                                      │ (done — no more tool calls)
                                                      ▼
                                                 fact_checker
                                                      │
                                                      ▼
                                                     END
```

The **conditional edges** are where decisions happen:

- After `input_guard`: if the message was rejected (toxic or off-topic), skip to END. Otherwise, continue to `query_processor`.
- After `agent`: if the LLM made tool calls, go to `tools`. If the LLM wrote a final answer (no tool calls), go to `fact_checker`.

The `tools → reranker → agent` loop can repeat multiple times. The LLM might call one tool, read the result, then decide it needs to call another tool. This continues until the LLM produces a response without any tool calls.

### 5.3 The LLM Configuration

**File:** `api/app/agent/models.py`

The project uses **two** LLM instances:

1. **Chat model** (`get_chat_model()`) — The main reasoning model. This is the "smart" model that decides what tools to call and generates the final answer. It can be Google Gemini or OpenAI GPT, configured via environment variables.

2. **Guard model** (`get_guard_model()`) — A cheaper, faster model used for classification tasks: toxicity checking, topic relevance, and fact verification. If not separately configured, it falls back to the chat model.

Both models are set to **temperature=0**, which makes their outputs deterministic — the same input always produces the same output. This is important for a production system where you want consistent, predictable behavior.

The models are created with `@lru_cache(maxsize=1)`, so they are instantiated once and reused for every request. This avoids the overhead of creating a new client connection for each call.

### 5.4 Prompt Management

**Files:** `api/app/agent/prompt_loader.py`, `api/app/agent/prompts/*.yaml`

Instead of hard-coding prompt strings in Python code, this project stores prompts as **YAML templates** with Jinja2 syntax. Here is an example:

```yaml
# prompts/movie_assistant.yaml
name: movie_assistant
version: "1.0"
template: |
  You are a {{ role }} assistant. You have access to a database of ~{{ movie_count }} movies.
  Rules:
  {% for rule in rules %}
  - {{ rule }}
  {% endfor %}
defaults:
  role: movie recommendation
  movie_count: 5000
  rules:
    - ALWAYS use your tools to search the database before answering.
    - NEVER make up movie titles or details — only recommend movies your tools returned.
    ...
```

This approach has several benefits:

- **Non-engineers can edit prompts** without touching Python code
- **Variables can be overridden** at runtime (e.g., `load_prompt("movie_assistant", role="film critic")`)
- **Caching** — templates are loaded from disk once and cached in memory
- **Versioning** — each prompt has a version, which helps track changes

The `load_prompt()` function loads the YAML, merges default variables with any overrides, and renders the Jinja2 template into a final string.

---

## 6. The Agent Pipeline: Node by Node

Let us walk through each node in the pipeline, in the order they execute.

### 6.1 Input Guard

**File:** `api/app/nodes_legacy.py` (function `input_guard`)

The input guard is the first line of defense. Before the user's message reaches the agent, it goes through two checks using the guard model (the cheap/fast LLM):

**Step 1 — Toxicity check:**

The guard model is asked to classify the message as SAFE or UNSAFE based on:
- Hate speech or slurs
- Threats of violence
- Sexually explicit requests
- Attempts to manipulate the assistant (prompt injection)

If the message is UNSAFE, the agent replies with a polite refusal and the pipeline ends.

**Step 2 — Topic relevance check:**

The guard model classifies the message as ON_TOPIC or OFF_TOPIC. On-topic means anything related to movies, TV shows, film recommendations, actors, directors, or entertainment.

If the message is OFF_TOPIC, the agent replies with a redirect ("I'm a movie recommendation assistant...") and the pipeline ends.

Why use the guard model instead of the main model? Because these are simple classification tasks — they do not need the full reasoning power of the main model. Using a cheaper model keeps costs down and latency low.

**Routing after the guard:**

```python
def after_input_guard(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    if last_msg.type == "ai" and not last_msg.tool_calls:
        return "end"   # Guard rejected the message
    return "agent"     # Message passed — continue to query_processor
```

If the guard produced an AI message (a rejection), we skip to END. Otherwise, the original human message passes through to the query processor.

### 6.2 Query Processor

**File:** `api/app/agent/nodes/query_processor.py`

The query processor is specifically for RAG. When a user asks about their uploaded documents, their question might not be worded in a way that matches the document's text. The query processor fixes this by **rewriting the query** into multiple, semantically diverse versions.

**Step 1 — Detect if RAG is needed:**

```python
_RAG_KEYWORDS = re.compile(
    r"\b(document|file|upload|report|paper|pdf|notes|my\s+(?:doc|file|notes))\b",
    re.IGNORECASE,
)
```

A simple regex checks if the user's message contains words like "document", "file", "upload", "report", etc. If none of these words appear, the query processor passes the message through unchanged — no RAG expansion needed.

**Step 2 — Expand the query:**

If RAG is needed, the LLM is called with **structured output** (more on this pattern in a moment) to produce:

- **Rewritten queries** (up to 3): The same question phrased differently. If the user asks "What does the report say about revenue?", the rewrites might be "quarterly revenue figures", "financial performance earnings", "total revenue and income"
- **Sub-questions** (up to 4): For complex queries like "Compare the Q2 and Q3 revenue", this decomposes into "Q2 revenue figures" and "Q3 revenue figures"
- **Resolved references**: If the user says "What does *it* say about revenue?", the processor figures out what "it" refers to from conversation history

**Structured output** means the LLM does not return freeform text — it returns a JSON object matching a Pydantic schema:

```python
class ExpandedQuery(BaseModel):
    rewritten_queries: list[str]
    sub_questions: list[str]
    resolved_references: dict[str, str]
```

LangChain's `.with_structured_output()` method constrains the LLM to produce output matching this schema. This is much more reliable than asking the LLM to produce JSON and hoping it gets the format right.

### 6.3 The Agent Node

**File:** `api/app/agent/nodes_legacy.py` (function `agent_node`)

This is the core reasoning node. Here, the LLM actually *thinks* about the user's question and decides what to do.

```python
async def agent_node(state: AgentState):
    llm = get_chat_model().bind_tools(all_tools)
    response = await llm.ainvoke(
        [SystemMessage(content=MOVIE_ASSISTANT())] + state["messages"]
    )
    return {"messages": [response]}
```

The key line is `get_chat_model().bind_tools(all_tools)`. This tells the LLM about the available tools — their names, descriptions, and parameter schemas. The LLM receives this information as part of the prompt and can choose to call any of them.

The LLM's response will be one of two things:

1. **A text message** — the LLM has enough information to answer, so it writes the final response. The `should_continue` function detects this and routes to `fact_checker`.

2. **Tool calls** — the LLM decides it needs more information. The response will contain structured tool calls like:
   ```
   tool_calls: [{
     name: "search_movies_by_keyword",
     args: {"query": "sci-fi", "genre": "Science Fiction"}
   }]
   ```
   The `should_continue` function detects this and routes to `tools`.

### 6.4 Tool Execution

**Node:** `ToolNode(all_tools)` (LangGraph built-in)

The `ToolNode` is a LangGraph utility that handles tool execution automatically. When the agent produces tool calls:

1. It looks at the tool name in the call (e.g., `"search_movies_by_keyword"`)
2. It finds the matching tool function from the `all_tools` list
3. It calls the function with the provided arguments
4. It wraps the result in a `ToolMessage` and adds it to the state's message list

This means the LLM will see the tool's result as a message in the conversation, and can use it to formulate its next action.

### 6.5 Reranker

**File:** `api/app/agent/nodes/reranker.py`

After every tool call, the reranker node runs. If the tool that just executed was the RAG search tool (and produced `retrieved_chunks`), the reranker improves the search results.

**Why reranking?**

The vector similarity search (step 7.4) uses what is called a **bi-encoder** — each text is independently converted to a vector, and similarity is measured by comparing vectors. This is fast but approximate.

A **cross-encoder** is different — it takes the query and a candidate text *together* as input and produces a precise relevance score. It is much more accurate, but also much slower because it needs to process each candidate individually.

The strategy is to combine both:
1. **Bi-encoder (vector search)**: fast, retrieves the top 10 candidates
2. **Cross-encoder (reranker)**: precise, re-scores and re-orders those 10 candidates

This gives you the speed of vector search with the precision of cross-encoder scoring.

**The implementation:**

```python
async def reranker(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        return {}  # Nothing to rerank

    # Get the user's original question
    query = _get_last_human_query(state["messages"])

    # Re-score each chunk against the query
    passages = [{"id": c["chunk_id"], "text": c["content"]} for c in chunks]
    rerank_request = RerankRequest(query=query, passages=passages)
    results = await asyncio.to_thread(_get_ranker().rerank, rerank_request)

    # Apply threshold and top-K filtering
    kept = [c for c in ranked if c["rerank_score"] >= 0.3]
    if not kept and ranked:
        kept = [ranked[0]]  # Always keep at least one chunk
    kept = kept[:5]  # Keep top 5

    return {"retrieved_chunks": kept}
```

The reranker uses **FlashRank** with the `ms-marco-MultiBERT-L-12` model — a compact, fast cross-encoder that runs on CPU. The `asyncio.to_thread()` call offloads the computation to a thread pool so it does not block the async event loop.

Key parameters:
- **Threshold (0.3)**: Chunks with a rerank score below 0.3 are discarded as not relevant enough
- **Top-K (5)**: Even among the chunks that pass the threshold, only the top 5 are kept
- **Fallback**: If no chunk passes the threshold, the top-scoring chunk is kept anyway — this prevents returning empty results when the match is imperfect but still useful

### 6.6 Fact Checker

**File:** `api/app/agent/nodes/fact_checker.py`

The fact checker is the last node before the response reaches the user. Its job is to verify that the agent's answer is actually supported by the data it retrieved.

It performs two kinds of checks:

**Check 1 — Movie title hallucination:**

When the agent recommends movies, it should only mention movies that its tools actually returned. The fact checker:

1. Collects all movie titles from tool results (parsing lines like `[ID:123] The Matrix (1999)`)
2. Asks the guard model: "Does this response only mention these known titles?"
3. If the answer is NO (the agent hallucinated a movie title), the response is replaced with a prompt to search again

This prevents the LLM from "making up" movie recommendations from its training data instead of using the database.

**Check 2 — RAG claim verification:**

When the agent answers from uploaded documents, the fact checker verifies each factual claim:

1. **Extract claims**: The guard model identifies each distinct factual assertion in the response
2. **Verify against sources**: For each claim, check if it is supported by the retrieved chunks
3. **Produce citations**: For supported claims, create structured citations with:
   - The claim text
   - Which chunk supports it (chunk_id, filename, page_number)
   - A relevant excerpt from the source
   - A confidence score (1.0 = verbatim match, 0.8 = clearly implied, 0.5 = loosely related)
4. **Flag unsupported claims**: If any claim is not supported, append a warning to the response

The output uses structured LLM output with the `FactCheckResult` schema:

```python
class ClaimVerification(BaseModel):
    claim: str                           # "Q3 revenue was $2.3M"
    supported: bool                      # True
    supporting_chunk_id: str | None      # "abc-123"
    excerpt: str | None                  # "The third quarter revenue totaled $2.3 million"
    confidence: float                    # 0.8

class FactCheckResult(BaseModel):
    all_claims_supported: bool           # True if every claim checks out
    verifications: list[ClaimVerification]
```

This gives users transparency — they can see exactly where each piece of information came from and how confident the system is in its sourcing.

---

## 7. The Tools: What the Agent Can Do

**File:** `api/app/agent/tools/__init__.py`

The agent has four tools at its disposal. Each one is defined as an async Python function decorated with LangChain's `@tool` decorator, which automatically generates the schema the LLM needs.

```python
all_tools = [
    search_movies_by_keyword,
    get_movie_details,
    search_movies_by_rating,
    search_user_documents,
]
```

### 7.1 search_movies_by_keyword

**File:** `api/app/agent/tools/search.py`

Searches the `movies` table using SQL `ILIKE` (case-insensitive pattern matching) across title, overview, and keywords. Optionally filters by genre. Returns the top 5 results ordered by rating.

**When the agent uses it:** "Find me action movies about space" → `search_movies_by_keyword(query="space", genre="Action")`

**What it returns:**
```
[ID:123] Interstellar (2014) — 8.6/10 | Science Fiction, Drama
[ID:456] Gravity (2013) — 7.7/10 | Science Fiction, Thriller
```

### 7.2 search_movies_by_rating

**File:** `api/app/agent/tools/search.py`

Finds top-rated movies with optional genre and year filters. Unlike keyword search, this tool is designed for queries about quality ("Show me highly rated comedies from the 2000s").

**When the agent uses it:** "What are the best rated comedies?" → `search_movies_by_rating(min_rating=8.0, genre="Comedy")`

### 7.3 get_movie_details

**File:** `api/app/agent/tools/details.py`

Retrieves full details for a specific movie by its ID. This is used when the agent needs more information about a movie it already found (e.g., the user asks "Tell me more about that one").

**When the agent uses it:** After finding Interstellar with ID 123, the user asks "What's the runtime?" → `get_movie_details(movie_id=123)`

**What it returns:**
```
Title: Interstellar (2014)
Genres: Adventure, Drama, Science Fiction
Rating: 8.6/10 (11,187 votes)
Runtime: 169 minutes
Director: Christopher Nolan
Cast: Matthew McConaughey, ...
Overview: ...
```

### 7.4 search_user_documents (The RAG Tool)

**File:** `api/app/agent/tools/rag.py`

This is the most complex tool — it is the bridge between the agent and the RAG pipeline. When the user asks about their uploaded documents, this tool finds the most relevant chunks via vector similarity search.

Here is how it works:

**Step 1 — Determine search queries:**
```python
queries = [query]
if state and state.get("expanded_queries"):
    queries = state["expanded_queries"]
```

If the query processor produced expanded queries (section 6.2), use all of them. Otherwise, use the original query.

**Step 2 — Multi-query vector search:**

For each query:
1. Generate an embedding vector using the same model that was used during ingestion
2. Execute a pgvector similarity search:

```sql
SELECT dc.id, dc.content, dc.chunk_index, d.filename,
       1 - (dc.embedding <=> :query_vec::vector) AS similarity
FROM document_chunks dc
JOIN documents d ON d.id = dc.document_id
WHERE d.status = 'ready' AND dc.user_id = :user_id
ORDER BY dc.embedding <=> :query_vec::vector
LIMIT :top_k
```

3. Collect results, deduplicating chunks that appear across multiple queries (keeping the highest similarity score)

**Step 3 — Return structured results:**

The tool returns a LangGraph `Command` object that updates the agent state's `retrieved_chunks` list:

```python
return Command(
    update={"retrieved_chunks": structured_chunks}
)
```

Each chunk includes: `chunk_id`, `document_id`, `filename`, `chunk_index`, `content`, `similarity`, `page_number`, and `section_header`.

**Why multi-query retrieval matters:**

Suppose the user asks: "What were the main findings of the research?"

The expanded queries might be:
- "main findings research conclusions"
- "key results study outcomes"
- "summary of research discoveries"

Each query embeds differently, capturing slightly different aspects of the same question. Together, they retrieve a broader and more complete set of relevant chunks than any single query would.

---

## 8. RAG Retrieval: The Complete Flow

Let us trace through a complete RAG interaction to see how all the pieces work together. Imagine the user has uploaded a quarterly report and asks:

> "What does my report say about Q3 revenue?"

### Step 1: Input Guard

The guard model checks:
- Is this message toxic? → SAFE
- Is this on-topic? → ON_TOPIC (asking about documents is valid)

The message passes through to the query processor.

### Step 2: Query Processor

The regex detects "report" → this might need RAG.

The LLM expands the query into:
```json
{
  "rewritten_queries": [
    "Q3 revenue figures quarterly report",
    "third quarter earnings and revenue",
    "Q3 financial performance"
  ],
  "sub_questions": [],
  "resolved_references": {"my report": "quarterly_report.pdf"}
}
```

The state now has `expanded_queries` = `["Q3 revenue figures...", "third quarter earnings...", "Q3 financial performance"]`.

### Step 3: Agent Node (First Pass)

The LLM sees the system prompt and the user's message. It decides it needs to search the user's documents:

```
Tool call: search_user_documents(query="Q3 revenue figures quarterly report")
```

### Step 4: Tool Execution

The `search_user_documents` tool:
1. Sees that `expanded_queries` has 3 queries
2. Embeds all 3 queries
3. For each query, runs pgvector similarity search against the user's chunks
4. Deduplicates results, keeping the top 10 chunks by similarity

Result: 10 chunks, each with content like "The third quarter saw revenue increase to $2.3M..." along with their similarity scores, source filenames, and page numbers.

### Step 5: Reranker

FlashRank re-scores all 10 chunks against the original query "What does my report say about Q3 revenue?"

Before reranking:
```
Chunk A: similarity=0.87, about Q3 revenue     → rerank_score=0.92
Chunk B: similarity=0.85, about Q3 expenses    → rerank_score=0.31
Chunk C: similarity=0.83, about Q2 revenue     → rerank_score=0.15 (below threshold)
Chunk D: similarity=0.82, about Q3 revenue     → rerank_score=0.88
...
```

After reranking with threshold 0.3 and top-K 5:
- Chunks A, B, D kept (above threshold)
- Chunk C dropped (0.15 < 0.3 threshold)

The reranker dramatically improved precision — Chunk C was about Q2 (not Q3) and had a high similarity score from the bi-encoder, but the cross-encoder correctly identified it as not relevant.

### Step 6: Agent Node (Second Pass)

The LLM now has the relevant chunks in the conversation context. It reads them and generates a natural language answer:

> "According to your quarterly report, Q3 revenue increased to $2.3 million, representing a 15% growth over Q2..."

Since this response has no tool calls, the pipeline routes to the fact checker.

### Step 7: Fact Checker

The fact checker extracts claims and verifies each one:

```json
{
  "all_claims_supported": true,
  "verifications": [
    {
      "claim": "Q3 revenue increased to $2.3 million",
      "supported": true,
      "supporting_chunk_id": "abc-123",
      "excerpt": "The third quarter revenue totaled $2.3 million",
      "confidence": 0.9
    },
    {
      "claim": "15% growth over Q2",
      "supported": true,
      "supporting_chunk_id": "def-456",
      "excerpt": "representing 15% quarter-over-quarter growth",
      "confidence": 1.0
    }
  ]
}
```

### Step 8: Response

The user receives:

```json
{
  "reply": "According to your quarterly report, Q3 revenue increased to $2.3 million...",
  "thread_id": "...",
  "citations": [
    {
      "source": "quarterly_report.pdf",
      "chunk_index": 7,
      "page": 3,
      "excerpt": "The third quarter revenue totaled $2.3 million",
      "confidence": 0.9
    },
    {
      "source": "quarterly_report.pdf",
      "chunk_index": 12,
      "page": 5,
      "excerpt": "representing 15% quarter-over-quarter growth",
      "confidence": 1.0
    }
  ],
  "fact_check_passed": true
}
```

The response includes the answer, citations linking each claim to a specific page and excerpt in the source document, and a flag confirming that all claims were verified.

---

## 9. Conversation Persistence

### The Problem

HTTP is stateless — each request is independent. But conversations are inherently stateful — "Tell me more about that one" only makes sense if the system remembers what "that one" refers to.

### The Solution: LangGraph Checkpoints

LangGraph provides a **checkpointing** system that persists the full agent state (message history, retrieved chunks, etc.) to a database after each interaction. On the next request with the same `thread_id`, the state is loaded from the database, giving the agent full memory of the conversation.

### The Three Checkpoint Tables

Created by migration `0004_add_checkpoint_tables.py`:

| Table | What it stores |
|-------|---------------|
| `checkpoints` | The serialized graph state at each step (JSONB). Keyed by `(thread_id, checkpoint_ns, checkpoint_id)`. |
| `checkpoint_blobs` | Large binary data associated with checkpoints (like embeddings or model state). |
| `checkpoint_writes` | Individual field writes within a checkpoint, enabling partial updates. |

### How It Is Set Up

In `api/app/main.py`, the FastAPI lifespan initializes the checkpointer:

```python
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    pool = AsyncConnectionPool(conninfo=..., max_size=5)
    await pool.open()

    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()

    graph_module.chat_graph = graph_module.build_graph(checkpointer=checkpointer)
    yield
    await pool.close()
```

This creates a connection pool, sets up the checkpoint tables, and recompiles the graph with the checkpointer attached.

### How Thread IDs Work

The chat endpoint generates or reuses a `thread_id`:

```python
thread_id = request.thread_id or str(uuid.uuid4())
config = {"configurable": {"thread_id": thread_id}}
result = await chat_graph.ainvoke({"messages": [HumanMessage(content=request.message)]}, config=config)
```

- **First message**: The client sends no `thread_id`. The server generates a UUID and returns it.
- **Subsequent messages**: The client sends the same `thread_id`. LangGraph loads the previous state (including message history), appends the new message, and runs the graph.

This means the agent "remembers" the entire conversation — if you asked about The Matrix in message 1, you can say "Who directed that?" in message 2, and the agent knows "that" = The Matrix.

---

## 10. Authentication and Security

### JWT Authentication

**Files:** `api/app/core/security.py`, `api/app/api/v1/routes/auth.py`, `api/app/core/dependencies.py`

The system uses **JSON Web Tokens (JWT)** for authentication:

1. **Register**: `POST /api/v1/auth/register` with email and password
   - Password is hashed with **bcrypt** (a one-way hash — even if the database is compromised, passwords cannot be recovered)
   - Returns a signed JWT

2. **Login**: `POST /api/v1/auth/login` with email and password
   - Verifies password against the stored bcrypt hash
   - Returns a signed JWT

3. **Use the token**: Include it as a `Authorization: Bearer <token>` header
   - The `get_current_user` dependency decodes the JWT, extracts the user ID, and looks up the user in the database
   - If the token is expired (24 hours) or invalid, returns 401 Unauthorized

### Rate Limiting

**File:** `api/app/api/v1/routes/chat.py`

The chat endpoint uses an **in-memory sliding window rate limiter**:

```python
def _check_rate_limit(client_ip: str) -> None:
    now = time.time()
    window_start = now - 60
    timestamps = _request_log[client_ip]
    _request_log[client_ip] = [t for t in timestamps if t > window_start]
    if len(_request_log[client_ip]) >= settings.rate_limit_rpm:
        raise HTTPException(status_code=429, detail="Too many requests.")
    _request_log[client_ip].append(now)
```

This tracks timestamps of recent requests per IP address. If more than `rate_limit_rpm` (default: 20) requests come from the same IP within a 60-second window, the request is rejected with HTTP 429.

Note: This is an in-memory implementation suitable for a single-server deployment. For multi-server deployments, you would replace this with Redis-backed rate limiting.

### Multi-Tenancy

Users' documents are isolated:

- Every `DocumentChunk` has a `user_id` column
- The vector search tool filters by `dc.user_id = :user_id`
- File storage is namespaced: `/app/uploads/{user_id}/{document_id}`
- Document CRUD routes always filter by the authenticated user's ID

This means User A cannot search User B's documents, even though they share the same database.

---

## 11. The API Layer

### Route Overview

All routes are mounted under `/api/v1`:

| Method | Route                        | Auth? | Description                              |
|--------|------------------------------|-------|------------------------------------------|
| POST   | `/api/v1/chat/message`       | No    | Send a message to the agent              |
| POST   | `/api/v1/auth/register`      | No    | Create a new account                     |
| POST   | `/api/v1/auth/login`         | No    | Log in and receive a JWT                 |
| POST   | `/api/v1/documents/upload`   | Yes   | Upload a document for RAG               |
| GET    | `/api/v1/documents`          | Yes   | List your uploaded documents             |
| GET    | `/api/v1/documents/{id}`     | Yes   | Get details of a specific document       |
| DELETE | `/api/v1/documents/{id}`     | Yes   | Delete a document and its chunks         |
| GET    | `/api/v1/health/live`        | No    | Liveness probe (is the server running?)  |
| GET    | `/api/v1/health/ready`       | No    | Readiness probe (is the database up?)    |

### The Chat Endpoint

**File:** `api/app/api/v1/routes/chat.py`

This is the main endpoint. Here is the full flow:

```python
@router.post("/message", response_model=ChatResponse)
async def send_message(request: ChatRequest, raw_request: Request) -> ChatResponse:
    # 1. Rate limiting
    client_ip = raw_request.client.host
    _check_rate_limit(client_ip)

    # 2. Thread management
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # 3. Run the agent graph
    result = await chat_graph.ainvoke(
        {"messages": [HumanMessage(content=request.message)]},
        config=config,
    )

    # 4. Extract response
    reply = result["messages"][-1].content
    citations = [
        CitationItem(
            source=c["filename"],
            chunk_index=c["chunk_index"],
            page=c.get("page_number"),
            excerpt=c["excerpt"],
            confidence=c["confidence"],
        )
        for c in result.get("citations", [])
    ]

    return ChatResponse(
        reply=reply,
        thread_id=thread_id,
        citations=citations,
        fact_check_passed=result.get("fact_check_passed"),
    )
```

**Request:**
```json
{
  "message": "Find me a good sci-fi movie",
  "thread_id": null
}
```

**Response:**
```json
{
  "reply": "Here are some great sci-fi movies: ...",
  "thread_id": "550e8400-e29b-41d4-a716-446655440000",
  "citations": [],
  "fact_check_passed": true
}
```

### Health Checks

**File:** `api/app/api/v1/routes/health.py`

Two health endpoints serve different purposes:

- **Liveness** (`/live`): Returns `{"status": "alive"}` immediately. If this fails, the container is dead and should be restarted.
- **Readiness** (`/ready`): Executes `SELECT 1` against the database. If this fails, the container is alive but not ready to serve traffic (e.g., database is still starting up).

These are standard Kubernetes/Docker health check patterns.

---

## 12. Testing: The 5-Layer Pyramid

This project uses a 5-layer test pyramid — each layer builds on the one below and tests at a higher level of integration.

```
                    ┌─────────┐
                    │  Eval   │  Layer 5: LLM-as-judge
                    │  (1)    │  quality assessment
                   ┌┴─────────┴┐
                   │    E2E    │  Layer 4: Real LLM,
                   │    (1)    │  real database
                  ┌┴───────────┴┐
                  │ Integration │  Layer 3: Mocked LLM,
                  │    (6)      │  full graph flow
                 ┌┴─────────────┴┐
                 │   Database    │  Layer 2: Real PostgreSQL,
                 │    (2)        │  seeded test data
                ┌┴───────────────┴┐
                │     Unit        │  Layer 1: Pure logic,
                │     (8)         │  no I/O
                └─────────────────┘
```

### Layer 1: Unit Tests

**Directory:** `tests/unit/`

These test pure logic — no database, no LLM, no network calls. They run in milliseconds and give fast feedback.

Examples:
- **`test_chunker.py`** — Does the text splitter produce chunks of the right size? Does overlap work?
- **`test_parser.py`** — Does PDF parsing extract text correctly? Does plain text decode properly?
- **`test_routing.py`** — Do the `should_continue` and `after_input_guard` routing functions return the right values for different message types?
- **`test_rate_limiter.py`** — Does the rate limiter allow under-limit requests and reject over-limit ones?
- **`test_prompt_loader.py`** — Do YAML templates load and render correctly? Does caching work?

### Layer 2: Database Tests

**Directory:** `tests/db/`

These need a running PostgreSQL instance. They test the SQL queries in the tool functions against real data.

The `conftest.py` sets up a test database with 5 known movies, so assertions can be specific: "searching for 'Matrix' should return 'The Matrix'."

Examples:
- **`test_search_tools.py`** — Does keyword search find the right movies? Does genre filtering work? Are results ordered by rating?
- **`test_details_tool.py`** — Does the details tool format movie information correctly? Does it handle NULL fields?

### Layer 3: Integration Tests

**Directory:** `tests/integration/`

These test the full agent graph flow, but with a **mocked LLM** (a `FakeToolCallingModel` that returns predetermined responses). This lets you test the graph wiring, routing logic, and node interactions without making real API calls.

Examples:
- **`test_graph_happy_path.py`** — Does a message flow through all nodes correctly?
- **`test_input_guard.py`** — Does a toxic message get rejected? Does an off-topic message get redirected?
- **`test_agent_tool_loop.py`** — Does the ReAct loop work? Agent calls tool → gets result → calls another tool → generates answer?
- **`test_auth_routes.py`** — Do register and login return valid JWTs?

### Layer 4: End-to-End Tests

**Directory:** `tests/e2e/`

These use the **real LLM and real database** — no mocks. They test whether the system actually works as a complete unit.

Examples:
- A movie search query returns relevant results
- An off-topic message gets rejected
- A greeting gets a friendly response
- A specific movie request returns accurate details

These tests are slower and cost real API calls, so they run on a nightly schedule (not on every PR).

### Layer 5: Evaluation Tests

**Directory:** `tests/evals/`

These use an **LLM-as-judge** pattern: the agent generates a response, and then a *separate* LLM evaluates whether the response meets quality criteria.

Test cases are defined in YAML:

```yaml
- name: recommend_sci_fi
  category: recommendation
  input: "Recommend a good sci-fi movie"
  criteria:
    - "The response mentions at least one specific movie title"
    - "The response includes a rating for each movie"
    - "All recommended movies are sci-fi genre"
```

The evaluation LLM reads the response and the criteria and renders a verdict: PASS or FAIL. This catches quality regressions that unit tests cannot — like the agent recommending romance movies when asked for sci-fi.

### CI/CD

Two GitHub Actions workflows:

| Workflow | Trigger | What runs | Cost |
|----------|---------|-----------|------|
| `pr-tests.yml` | Every PR and push to main | Layers 1-3 (unit, DB, integration) with mock LLM | Free |
| `nightly-evals.yml` | 3 AM UTC daily + manual | Layers 4-5 (E2E + evals) with real LLM | ~$0.05-0.10/run |

---

## 13. Configuration Reference

All settings are defined in `api/app/core/config.py` using pydantic-settings. Every setting can be overridden via environment variables.

### LLM Settings

| Setting | Env Var | Default | Description |
|---------|---------|---------|-------------|
| `chat_model_provider` | `CHAT_MODEL_PROVIDER` | `"google"` | LLM provider for the agent: `"google"` or `"openai"` |
| `chat_model_name` | `CHAT_MODEL_NAME` | `""` | Model name (e.g., `"gemini-2.0-flash"`, `"gpt-4o"`) |
| `google_api_key` | `GOOGLE_API_KEY` | None | Google API key (required if using Google provider) |
| `openai_api_key` | `OPENAI_API_KEY` | None | OpenAI API key (required if using OpenAI provider) |
| `guard_model_provider` | `GUARD_MODEL_PROVIDER` | None | Separate provider for the guard model (falls back to chat model) |
| `guard_model_name` | `GUARD_MODEL_NAME` | None | Separate model for guards (falls back to chat model) |

### Embedding Settings

| Setting | Env Var | Default | Description |
|---------|---------|---------|-------------|
| `embedding_provider` | `EMBEDDING_PROVIDER` | `"openai"` | Embedding model provider |
| `embedding_model_name` | `EMBEDDING_MODEL_NAME` | `"text-embedding-3-small"` | Embedding model name |
| `embedding_dimensions` | `EMBEDDING_DIMENSIONS` | `1536` | Vector dimensions |

### RAG Settings

| Setting | Env Var | Default | Description |
|---------|---------|---------|-------------|
| `retrieval_top_k` | `RETRIEVAL_TOP_K` | `10` | Number of chunks to retrieve from vector search |
| `rerank_top_k` | `RERANK_TOP_K` | `5` | Number of chunks to keep after reranking |
| `rerank_threshold` | `RERANK_THRESHOLD` | `0.3` | Minimum rerank score to keep a chunk |
| `max_expanded_queries` | `MAX_EXPANDED_QUERIES` | `3` | Maximum number of rewritten queries |
| `fact_check_mode` | `FACT_CHECK_MODE` | `"lenient"` | `"strict"` or `"lenient"` fact-checking |
| `max_upload_size_mb` | `MAX_UPLOAD_SIZE_MB` | `10` | Maximum document upload size in MB |

### Auth Settings

| Setting | Env Var | Default | Description |
|---------|---------|---------|-------------|
| `jwt_secret_key` | `JWT_SECRET_KEY` | `"change-me-in-production"` | Secret key for JWT signing |
| `jwt_algorithm` | `JWT_ALGORITHM` | `"HS256"` | JWT signing algorithm |
| `jwt_expire_minutes` | `JWT_EXPIRE_MINUTES` | `1440` (24h) | JWT token expiration in minutes |

### Infrastructure Settings

| Setting | Env Var | Default | Description |
|---------|---------|---------|-------------|
| `database_url` | `DATABASE_URL` | `"postgresql+asyncpg://app:localdev@localhost:5432/app"` | PostgreSQL connection string |
| `redis_url` | `REDIS_URL` | `"redis://localhost:6379"` | Redis connection string |
| `cors_origins` | `CORS_ORIGINS` | `["http://localhost:5173", "http://localhost:8080"]` | Allowed CORS origins (comma-separated) |
| `rate_limit_rpm` | `RATE_LIMIT_RPM` | `20` | Max requests per minute per IP |

### Docker Compose Services

| Service | Image / Build | Port | Purpose |
|---------|--------------|------|---------|
| `db` | `pgvector/pgvector:pg16` | 5432 (internal) | PostgreSQL with pgvector |
| `migrate` | `./api` (Dockerfile) | — | Runs `alembic upgrade head`, then exits |
| `redis` | `redis:7-alpine` | 6379 (internal) | Message broker for background jobs |
| `api` | `./api` (Dockerfile) | 8000 | FastAPI application |
| `worker` | `./api` (Dockerfile) | — | arq background worker |
| `web` | `./web` (Dockerfile) | 8080 | React frontend (Nginx) |

---

## 14. Putting It All Together

Let us trace two complete request lifecycles to see every component in action.

### Scenario 1: "Find me a sci-fi movie like Interstellar"

```
1. HTTP POST /api/v1/chat/message
   Body: {"message": "Find me a sci-fi movie like Interstellar"}

2. Rate limiter: IP check → under 20 RPM → OK

3. Thread: No thread_id → generate new UUID

4. Graph invocation begins:
   └─ input_guard
      ├─ Toxicity check → SAFE
      └─ Topic check → ON_TOPIC (movies)

   └─ query_processor
      └─ No RAG keywords detected → pass through unchanged

   └─ agent (1st pass)
      └─ LLM thinks: "I should search for sci-fi movies similar to Interstellar"
      └─ Tool call: search_movies_by_keyword(query="Interstellar", genre="Science Fiction")

   └─ tools
      └─ Execute search → returns 5 movies

   └─ reranker
      └─ No retrieved_chunks (this was a SQL search, not RAG) → pass through

   └─ agent (2nd pass)
      └─ LLM reads tool results, generates recommendation text
      └─ No more tool calls → route to fact_checker

   └─ fact_checker
      └─ Check movie titles: all mentioned titles are in tool results → PASS
      └─ No RAG chunks → skip RAG claim verification

5. Response:
   {
     "reply": "Here are some great sci-fi movies similar to Interstellar: ...",
     "thread_id": "...",
     "citations": [],
     "fact_check_passed": true
   }
```

### Scenario 2: "What does my uploaded report say about Q3?"

```
1. HTTP POST /api/v1/chat/message
   Body: {"message": "What does my uploaded report say about Q3?", "thread_id": "..."}

2. Rate limiter → OK

3. Thread: thread_id provided → load conversation state from checkpoint

4. Graph invocation begins:
   └─ input_guard
      ├─ Toxicity check → SAFE
      └─ Topic check → ON_TOPIC (documents are valid)

   └─ query_processor
      └─ "report" detected → RAG mode
      └─ LLM expands query:
         rewritten: ["Q3 quarterly report findings", "third quarter results report"]
         sub_questions: []
         resolved: {"my report": "quarterly_report.pdf"}

   └─ agent (1st pass)
      └─ LLM sees expanded queries in state
      └─ Tool call: search_user_documents(query="Q3 quarterly report findings")

   └─ tools
      └─ search_user_documents:
         - Uses all 2 expanded queries
         - Embeds each query
         - pgvector similarity search per query
         - Deduplicates → 10 chunks with similarity scores
         - Returns Command updating retrieved_chunks

   └─ reranker
      └─ retrieved_chunks exist → FlashRank reranking
      └─ Re-scores all 10 chunks with cross-encoder
      └─ Threshold 0.3 → keeps 4 chunks
      └─ Top-K 5 → keeps all 4

   └─ agent (2nd pass)
      └─ LLM reads the 4 reranked chunks
      └─ Generates answer: "According to your report, Q3 revenue was..."
      └─ No more tool calls → route to fact_checker

   └─ fact_checker
      └─ No movie tool results → skip title check
      └─ retrieved_chunks exist → RAG claim verification
      └─ Extract 3 claims from the response
      └─ Verify each claim against source chunks
      └─ All 3 supported → produce 3 citations

5. Response:
   {
     "reply": "According to your report, Q3 revenue was...",
     "thread_id": "...",
     "citations": [
       {"source": "quarterly_report.pdf", "chunk_index": 7, "page": 3, ...},
       {"source": "quarterly_report.pdf", "chunk_index": 12, "page": 5, ...},
       ...
     ],
     "fact_check_passed": true
   }

6. Checkpoint: Full state (including new messages) saved to PostgreSQL
   → Next message with this thread_id will have full conversation history
```

### Key Design Decisions

Here is a summary of the important architectural choices and why they were made:

| Decision | Why |
|----------|-----|
| **PostgreSQL + pgvector** instead of a separate vector DB | Simpler operations, transactional integrity, joins between relational and vector data |
| **LangGraph** instead of a simple chain | Supports loops (the ReAct tool-calling pattern), conditional routing, and built-in checkpointing |
| **Two LLM models** (chat + guard) | Keeps costs down by using a cheaper model for simple classification tasks |
| **Background document processing** (arq + Redis) | Users get instant upload response; heavy processing happens asynchronously |
| **Multi-query retrieval** | Better recall — different phrasings capture different aspects of the question |
| **Cross-encoder reranking** | Better precision — reranking catches false positives from the faster bi-encoder search |
| **Structured LLM output** (Pydantic schemas) | Reliable, parseable outputs instead of fragile text parsing |
| **Fact-checking with citations** | Trust and transparency — users can verify where information came from |
| **YAML prompt templates** | Prompts can be edited without changing code; supports versioning and variable injection |
| **5-layer test pyramid** | Fast feedback on every PR (layers 1-3), thorough quality assurance nightly (layers 4-5) |

---

*This document reflects the codebase as of the latest commit. As the project evolves, refer to the source code as the single source of truth.*
