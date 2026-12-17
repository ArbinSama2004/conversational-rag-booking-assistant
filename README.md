# Conversational RAG Backend

Two REST APIs built with FastAPI:

1. **Document ingestion**: upload a PDF or TXT file, chunk it, embed it, store vectors in Qdrant and metadata in SQLite.
2. **Conversational RAG**: ask questions about the uploaded documents over multiple turns, and book an interview in the same chat.

## Stack

| Concern | Choice |
|---|---|
| API | FastAPI |
| LLM | Ollama `qwen2.5:1.5b` |
| Embeddings | Ollama `nomic-embed-text:latest` (768 dimensions) |
| Text splitting, model clients | LangChain (no chains; the RAG flow is hand-written) |
| Vector DB | Qdrant |
| Chat memory | Redis |
| Metadata and bookings | SQLite + SQLAlchemy |
| Tooling | uv, Makefile, Docker Compose, pytest, ruff, mypy |

## Setup

You need [uv](https://docs.astral.sh/uv/), Docker, [Ollama](https://ollama.com) and `make`.

```bash
make install   # create the virtualenv and install dependencies
make models    # pull qwen2.5:1.5b and nomic-embed-text
make up        # start Qdrant and Redis
make run       # start the API on http://localhost:8000
make down      # stops and removes all containers
```

Interactive API docs: http://localhost:8000/docs

Configuration is optional. To change a default, copy `.env.example` to `.env`.
```bash
cp .env.example .env
```

## Try it

**1. Upload a document** (`chunking_strategy` is `fixed` or `recursive`)

```bash
curl -F "file=@/path/to/file.pdf" -F "chunking_strategy=recursive" \
  http://localhost:8000/api/v1/documents
```

**2. Ask a question**, then a follow-up with the same `session_id`

```bash
curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "How much annual leave do employees get?"}' \
  http://localhost:8000/api/v1/chat

curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Can it be carried over?"}' \
  http://localhost:8000/api/v1/chat
```

**3. Book an interview** (use a future date), check the summary, then confirm

```bash
curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Book an interview for Asha, asha@example.com, on 2027-02-10 at 14:30"}' \
  http://localhost:8000/api/v1/chat

curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "yes"}' \
  http://localhost:8000/api/v1/chat
```

## Endpoints

### `POST /api/v1/documents`

`multipart/form-data` with `file` and optional `chunking_strategy` (default `recursive`).

| Status | Meaning |
|---|---|
| 201 | Stored. Returns `id`, `filename`, `chunking_strategy`, `chunk_count`, `created_at` |
| 413 | File larger than 10 MB |
| 415 | Not a `.pdf` or `.txt` file |
| 422 | No extractable text, corrupt PDF, non-UTF-8 text, or unknown strategy |
| 503 | Ollama or Qdrant unavailable |

### `POST /api/v1/chat`

JSON body: `{"session_id": "...", "message": "..."}`. Returns `session_id`, `answer`, `sources` and `booking_id` (set only on the turn that saves a booking).

| Status | Meaning |
|---|---|
| 200 | Answer, booking prompt, or booking confirmation |
| 422 | Invalid request body |
| 503 | Ollama, Qdrant or Redis unavailable |

## Development

```bash
make test     # 41 tests; no Docker or Ollama needed
make lint     # ruff + mypy (strict)
make format
```

Tests use Qdrant's in-memory mode and small fakes for Redis and the models. They verify the application logic, not the quality of model output.

## Project layout

```
backend/
  src/app/
    api/
      routes/          HTTP endpoints (thin)
      dependencies.py  wires everything together
    core/              settings, exceptions
    schemas/           Pydantic models
    models/            SQLAlchemy tables
    services/          business logic: ingestion, RAG, booking
    repositories/      data access: Qdrant, document metadata, bookings
    infrastructure/    clients: embeddings, LLM, Redis memory, database engine
    main.py            FastAPI app and error handler
  tests/
docs/
  architecture.md         components and design decisions
  implementation-flow.md  how each request travels through the code
```

## Known limitations

Deliberate, to keep the assignment small:

- No authentication. `session_id` is supplied by the client and trusted.
- No OCR, so scanned PDFs are rejected.
- All uploaded documents share one collection; uploading the same file twice stores it twice.
- Booking does not check for slot conflicts, and uses the server's local time.
- Booking is only considered when a message contains a word like *book*, *schedule* or *interview*, or a booking is already in progress.
- A 1.5B model can misread dates, especially relative ones ("next Friday"). That is why the user confirms the details before anything is saved. `YYYY-MM-DD` is the most reliable input.
- Concurrent messages on the same session are not locked.
- Tables are created with `create_all`; there are no migrations.
