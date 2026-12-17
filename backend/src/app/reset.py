"""Wipe stored data to start fresh. Run from the backend folder, for example:

    uv run python -m app.reset --documents     # uploaded files: vectors + metadata
    uv run python -m app.reset --chats         # chat history and unfinished booking drafts
    uv run python -m app.reset --bookings      # confirmed interview bookings
    uv run python -m app.reset --all --yes     # everything, without the confirmation prompt

The running API needs no restart: it reads Qdrant, Redis and the database on every request.
"""

import argparse
from collections.abc import Sequence

from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.infrastructure.database import create_db_engine
from app.models import Base, Booking, Document

# ChatMemory stores "chat:<session_id>:history" and "chat:<session_id>:booking".
CHAT_KEY_PATTERN = "chat:*"


def _clear_table(engine: Engine, model: type[Base]) -> int:
    with Session(engine) as session:
        count = session.scalar(select(func.count()).select_from(model)) or 0
        session.execute(delete(model))
        session.commit()
        return count


def clear_documents(client: QdrantClient, collection: str, engine: Engine) -> tuple[int, int]:
    """Delete the Qdrant collection and the document rows. Return (chunks, documents)."""
    chunks = 0
    if client.collection_exists(collection):
        chunks = client.count(collection, exact=True).count
        client.delete_collection(collection)  # recreated automatically by the next upload
    return chunks, _clear_table(engine, Document)


def clear_chats(redis: Redis) -> int:
    """Delete every chat history and booking draft. Return how many Redis keys were removed."""
    keys = list(redis.scan_iter(match=CHAT_KEY_PATTERN))
    if keys:
        redis.delete(*keys)
    return len(keys)


def clear_bookings(engine: Engine) -> int:
    return _clear_table(engine, Booking)


def _confirm(settings: Settings, documents: bool, chats: bool, bookings: bool) -> bool:
    print("This will permanently delete:")
    if documents:
        print(
            f"  - documents: Qdrant collection '{settings.qdrant_collection}' "
            f"at {settings.qdrant_url} and the documents table in {settings.database_url}"
        )
    if chats:
        print(f"  - chats: all 'chat:*' keys in Redis at {settings.redis_url}")
    if bookings:
        print(f"  - bookings: the bookings table in {settings.database_url}")
    return input("Type 'yes' to continue: ").strip().lower() == "yes"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clear stored documents, chats and bookings.")
    parser.add_argument("--documents", action="store_true", help="uploaded documents")
    parser.add_argument("--chats", action="store_true", help="chat history and booking drafts")
    parser.add_argument("--bookings", action="store_true", help="confirmed bookings")
    parser.add_argument("--all", action="store_true", help="documents, chats and bookings")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args(argv)

    documents = args.documents or args.all
    chats = args.chats or args.all
    bookings = args.bookings or args.all
    if not (documents or chats or bookings):
        parser.error("choose what to clear: --documents, --chats, --bookings or --all")

    settings = get_settings()
    if not args.yes and not _confirm(settings, documents, chats, bookings):
        print("Cancelled. Nothing was deleted.")
        return 1

    engine = create_db_engine(settings.database_url)
    if documents:
        client = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
        chunks, rows = clear_documents(client, settings.qdrant_collection, engine)
        print(f"Deleted {chunks} chunks and {rows} document records.")
    if chats:
        redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=5)
        print(f"Deleted {clear_chats(redis)} chat keys.")
    if bookings:
        print(f"Deleted {clear_bookings(engine)} bookings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
