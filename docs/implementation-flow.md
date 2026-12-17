# Implementation flow

A walkthrough of the code, in the order it runs. Good to read before an interview.

## 1. How a FastAPI request flows

1. `main.py` creates the app. On startup, `lifespan` calls `build_container()` once, which creates the database engine, Qdrant client, Redis client, LLM and services.
2. A request arrives and FastAPI matches it to a function in `api/routes/`.
3. FastAPI validates the input against the type hints and Pydantic models. Bad input gets a 422 before our code runs.
4. `Depends(get_container)` hands the route the services built in step 1.
5. The route calls one service function and returns the result. `response_model` controls the JSON that goes out.
6. If a service raises an `AppError`, the handler in `main.py` converts it to the right status code.

## 2. Document ingestion

Start at `services/ingestion.py`.

```mermaid
sequenceDiagram
    participant R as api/routes/documents.py
    participant I as ingestion.py
    participant O as Ollama
    participant Q as Qdrant
    participant S as SQLite
    R->>I: filename, bytes, strategy
    I->>I: check size
    I->>I: extract_text (pypdf or UTF-8)
    I->>I: chunk_text (fixed or recursive)
    I->>O: embed all chunks
    O-->>I: one 768-d vector per chunk
    I->>Q: upsert vectors + payload
    I->>S: insert metadata row
    Note over I,Q: if the insert fails, delete the vectors
    I-->>R: Document
```

The two strategies, on the text `"The cat sat on the mat"` with a small chunk size:

- **fixed** counts characters and cuts: `"The cat sa"`, `"t on the m"`, `"at"`. Predictable, but splits words.
- **recursive** tries `\n\n`, then `\n`, then spaces: `"The cat"`, `"sat on the"`, `"mat"`. Keeps meaning together, so it usually retrieves better.

## 3. Qdrant retrieval

See `VectorStore.search` in `repositories/vector_store.py`.

1. Embed the query with the same model used for the chunks (prefix `search_query:`).
2. Ask Qdrant for the `TOP_K` points whose vectors have the highest cosine similarity to it.
3. Each point's payload holds the chunk text, filename and index. Convert them into `Source` objects.
4. `services/rag.py` joins those texts into the "Context" section of the prompt and asks the LLM to answer from it only.

## 4. Redis conversation memory

See `infrastructure/redis.py` and `services/rag.py`.

The LLM is stateless: it remembers nothing between calls. Memory is just us saving messages and sending them again.

1. After every turn, the user message and the answer are appended to the Redis list `chat:{session_id}:history`.
2. `LTRIM` keeps the last 10 messages and `EXPIRE` deletes the session after an hour of inactivity.
3. On the next question, the history is loaded and used twice:
   - to **rewrite** the question. "Can I carry it over?" becomes "Can annual leave be carried over?". Without this, vector search has no idea what "it" is.
   - to **answer**, as part of the final prompt.

## 5. Booking workflow

See `BookingService.handle` in `services/booking.py`.

```mermaid
flowchart TD
    M[User message] --> A{Booking in progress,<br>or a word like 'book'?}
    A -- no --> RAG[Answer with RAG]
    A -- yes --> C{'cancel'?}
    C -- yes --> X[Delete draft]
    C -- no --> Y{'yes' and all<br>fields present?}
    Y -- yes --> S[Save to SQLite<br>delete draft]
    Y -- no --> L[LLM extracts intent + fields as JSON]
    L --> Q{Just a question?}
    Q -- yes --> RAG
    Q -- no --> V[Python validates and merges<br>into the draft in Redis]
    V --> F{Any field missing?}
    F -- yes --> P[Ask for the missing fields]
    F -- no --> K[Show summary, ask for 'yes']
```

Example:

| User says | Draft in Redis afterwards | Reply |
|---|---|---|
| I want to book an interview | all empty | Please provide your name, email, date, time |
| I'm Asha, asha@example.com | name, email | Please provide your date, time |
| 2027-02-10 at 14:30 | all four | Summary + "Reply yes to confirm" |
| yes | deleted | Your interview is booked. Booking ID: 1 |

## Questions you might be asked

- **Why not RetrievalQAChain?** It was disallowed, and writing the steps by hand makes each one visible and testable.
- **Why Redis for memory and SQLite for bookings?** History is temporary and benefits from TTL. Bookings must persist.
- **Why not let the LLM save the booking directly?** It can invent an email or misread a date. Validation and confirmation are cheap; a wrong booking is not.
- **What happens if Ollama is down?** The client raises, `infrastructure/llm.py` or `repositories/vector_store.py` converts it to `ServiceUnavailableError`, and the API returns 503.
- **How are the tests fast without Docker?** Services receive their dependencies as constructor arguments, so tests pass in an in-memory Qdrant and fake Redis and LLM.
