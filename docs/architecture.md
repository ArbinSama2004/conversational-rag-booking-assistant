# Architecture

## Components

```mermaid
flowchart TD
    Client --> API["api/routes/ (FastAPI)"]
    API --> Ingestion["services/ingestion.py"]
    API --> Chat["services/rag.py: ChatService"]
    Ingestion --> VS["repositories/vector_store.py"]
    Ingestion --> DocRepo["repositories/document_repository.py"]
    Chat --> Booking["services/booking.py"]
    Chat --> RAG["services/rag.py: RAGService"]
    Chat --> Memory["infrastructure/redis.py"]
    Booking --> Memory
    Booking --> LLM["infrastructure/llm.py"]
    Booking --> BookRepo["repositories/booking_repository.py"]
    RAG --> LLM
    RAG --> VS
    VS --> Qdrant[(Qdrant)]
    VS --> Embed["Ollama qwen3-embedding:0.6b"]
    LLM --> Qwen["Ollama qwen2.5:3b"]
    Memory --> Redis[(Redis)]
    DocRepo --> SQLite[(SQLite)]
    BookRepo --> SQLite
```

## Layers

| Layer            | Folder                                     | Knows about                   | Does not know about          |
| ---------------- | ------------------------------------------ | ----------------------------- | ---------------------------- |
| API handling     | `api/routes/`                              | HTTP, request/response models | Qdrant, Redis, prompts       |
| Data definitions | `schemas/`, `models/`                      | Field names and types         | How data is used             |
| Business logic   | `services/`                                | Workflow and rules            | Routes, status-code handling |
| Persistence      | `repositories/`, `infrastructure/redis.py` | One datastore each            | Business rules               |

## Where data lives

| Data                 | Store                                    | Why                                                                                 |
| -------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------- |
| Chunk text + vectors | Qdrant                                   | Similarity search. The text is kept in the point payload, so retrieval is one call. |
| Document metadata    | SQLite                                   | Small, structured, permanent.                                                       |
| Confirmed bookings   | SQLite                                   | Small, structured, permanent.                                                       |
| Chat history         | Redis list `chat:{session_id}:history`   | Short-lived, read on every turn. Trimmed to 10 messages, expires after 1 hour.      |
| Booking in progress  | Redis string `chat:{session_id}:booking` | Temporary by nature. Expires if the user walks away.                                |

## Key decisions

- **Custom RAG.** `services/rag.py` does query rewriting, retrieval, prompt building and generation explicitly. LangChain supplies only splitters and model clients.
- **The LLM proposes, Python decides.** For bookings the model returns JSON matching a Pydantic schema. Code validates each value, drops values not supported by the user's message, and waits for an explicit "yes" before writing to the database. Small models hallucinate, so they are not given write access.
- **Task prefixes on embeddings.** `nomic-embed-text` expects `search_document:` on stored text and `search_query:` on queries.
- **Vectors first, metadata second.** Qdrant and SQLite have no shared transaction. If the SQLite insert fails, ingestion deletes the vectors it just wrote.
- **Synchronous endpoints.** Routes are plain `def`, which FastAPI runs in a thread pool. This avoids async complexity and is sufficient at demo scale.
- **One error type at the boundary.** Expected failures subclass `AppError` and carry their status code. A single handler in `main.py` turns them into JSON responses.
- **Manual wiring.** `api/dependencies.py` creates each object once at startup and passes it where it is needed. Tests build the same objects with fakes.
