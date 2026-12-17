# Conversational RAG Backend

Two REST APIs built with FastAPI:

1. **Document ingestion**: upload a PDF or TXT file, chunk it, embed it, store vectors in Qdrant and metadata in SQLite.
2. **Conversational RAG**: ask questions about the uploaded documents over multiple turns, and book an interview in the same chat.

## Stack

| Concern                       | Choice                                              |
| ----------------------------- | --------------------------------------------------- |
| API                           | FastAPI                                             |
| LLM                           | Ollama `qwen2.5:3b`                                 |
| Embeddings                    | Ollama `nomic-embed-text` (768 dimensions)          |
| Text splitting, model clients | LangChain (no chains; the RAG flow is hand-written) |
| Vector DB                     | Qdrant                                              |
| Chat memory                   | Redis                                               |
| Metadata and bookings         | SQLite + SQLAlchemy                                 |
| Tooling                       | uv, Makefile, Docker Compose, pytest, ruff, mypy    |

## Setup

You need [uv](https://docs.astral.sh/uv/), Docker, [Ollama](https://ollama.com) and `make`.

```bash
make install   # create the virtualenv and install dependencies
make models    # pull qwen2.5:3b and nomic-embed-text
make up        # start Qdrant and Redis
make run       # start the API on http://localhost:8000
```

Interactive API docs: http://localhost:8000/docs (opening http://localhost:8000/ redirects there)

Configuration is optional. To change a default, copy `.env.example` to `.env`.

The embedding model runs with a 2048-token context window (`EMBEDDING_NUM_CTX`), which keeps memory use low. If you raise `CHUNK_SIZE` a lot, raise this too.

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

**4. Look up or cancel a booking** (use the `booking_id` from the confirmation)

```bash
curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "show booking id 1"}' \
  http://localhost:8000/api/v1/chat

curl -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "cancel booking 1"}' \
  http://localhost:8000/api/v1/chat
```

You can also ask for several at once (`show booking id 1 2 and 3`, `tell me about all the bookings`, `cancel booking id 1 and 3`).

Bookings are scoped to the `session_id` that made them. Cancelling deletes the booking. Each email can have one booking: booking again with the same email (in any session) is refused and the existing Booking ID is shown. Cancel the booking first to reuse the email.

## Reset stored data

Nothing is cached inside the API process: documents live in Qdrant and SQLite, chat history and booking drafts in Redis, and confirmed bookings in SQLite. To start fresh, run the reset script. The API does not need a restart.

```bash
make reset-documents   # uploaded documents: Qdrant vectors + documents table
make reset-chats       # all chat history and unfinished booking drafts (Redis)
make reset-bookings    # confirmed interview bookings
make reset-all         # all of the above
```

Or call it directly from `backend/`, where `--yes` skips the confirmation prompt:

```bash
uv run python -m app.reset --documents --chats --yes
```

It lists what it will delete and asks you to type `yes` first. Notes:

- Only Redis keys starting with `chat:` are removed; it never flushes the whole Redis.
- The Qdrant collection is dropped and recreated automatically on the next upload.
- With the default `sqlite:///./app.db`, run it from `backend/` (the same place you start the server) so it targets the same database file.
- This is deliberately a command-line tool and not an API endpoint: there is no authentication, so an endpoint like this would let anyone delete all data.

## Endpoints

### `POST /api/v1/documents`

`multipart/form-data` with `file` and optional `chunking_strategy` (default `recursive`).

| Status | Meaning                                                                            |
| ------ | ---------------------------------------------------------------------------------- |
| 201    | Stored. Returns `id`, `filename`, `chunking_strategy`, `chunk_count`, `created_at` |
| 413    | File larger than 10 MB                                                             |
| 415    | Not a `.pdf` or `.txt` file                                                        |
| 422    | No extractable text, corrupt PDF, non-UTF-8 text, or unknown strategy              |
| 503    | Ollama or Qdrant unavailable                                                       |

### `POST /api/v1/chat`

JSON body: `{"session_id": "...", "message": "..."}`. Returns `session_id`, `answer`, `sources` and `booking_id` (set when a booking is saved or looked up).

A message is routed in this order: saved-booking lookups and cancellations (for example "show booking id 4", "cancel booking 4"), booking requests and drafts, greetings and "what can you do" questions, then document Q&A. Retrieved chunks scoring below `MIN_SCORE` are ignored, and if none remain the answer says nothing relevant was found and `sources` is empty.

| Status | Meaning                                         |
| ------ | ----------------------------------------------- |
| 200    | Answer, booking prompt, or booking confirmation |
| 422    | Invalid request body                            |
| 503    | Ollama, Qdrant or Redis unavailable             |

## Development

```bash
make test     # no Docker or Ollama needed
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
    reset.py           command-line tool that clears documents, chats and bookings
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
- Booking is only considered when a message contains a word like _book_, _schedule_ or _interview_, or a booking is already in progress.
- Bookings can be looked up and cancelled only from the `session_id` that made them, and only by `booking id N` or "my booking/interview". There is no lookup by email.
- `MIN_SCORE` (default 0.5) is a starting guess for `nomic-embed-text`. If real questions are answered with "couldn't find anything relevant", lower it; if unrelated questions still return sources, raise it.
- The name, email, date and time are read from the message by code first (`tomorrow`, `friday`, `20 dec 2026`, `10pm`, `22:00`, `YYYY-MM-DD`); the LLM is only a fallback, and it can misread other phrasings such as "next week". That is why the user confirms the details before anything is saved. Numeric dates like `10/12/2026` are left to the LLM.
- Concurrent messages on the same session are not locked.
- Tables are created with `create_all`; there are no migrations.