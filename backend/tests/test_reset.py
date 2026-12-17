import datetime as dt
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.models import Booking, Document
from app.repositories import booking_repository
from app.repositories.document_repository import save_document
from app.repositories.vector_store import VectorStore
from app.reset import clear_bookings, clear_chats, clear_documents
from app.schemas.booking import BookingDraft


class FakeRedis:
    def __init__(self, keys: list[str]) -> None:
        self.data: dict[str, Any] = dict.fromkeys(keys, "x")

    def scan_iter(self, match: str) -> list[str]:
        prefix = match.rstrip("*")
        return [key for key in self.data if key.startswith(prefix)]

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.data.pop(key, None)


def count(engine: Engine, model: type[Any]) -> int:
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(model)) or 0


def test_clear_documents_removes_vectors_and_metadata(
    qdrant: QdrantClient, vector_store: VectorStore, engine: Engine
) -> None:
    vector_store.add("d1", "a.txt", ["one", "two"])
    save_document(engine, "d1", "a.txt", "recursive", 2)

    assert clear_documents(qdrant, "test", engine) == (2, 1)

    assert not qdrant.collection_exists("test")
    assert count(engine, Document) == 0
    assert vector_store.search("one", 3) == []  # the collection is recreated on demand


def test_clear_documents_when_nothing_was_uploaded(qdrant: QdrantClient, engine: Engine) -> None:
    assert clear_documents(qdrant, "test", engine) == (0, 0)


def test_clear_chats_only_touches_chat_keys() -> None:
    redis = FakeRedis(["chat:a:history", "chat:a:booking", "chat:b:history", "other:key"])
    assert clear_chats(redis) == 3  # type: ignore[arg-type]
    assert list(redis.data) == ["other:key"]


def test_clear_bookings_leaves_documents(engine: Engine) -> None:
    draft = BookingDraft(name="A", email="a@example.com", date=dt.date(2030, 1, 1), time=dt.time(9))
    booking_repository.save_booking(engine, "s1", draft)
    save_document(engine, "d1", "a.txt", "recursive", 1)

    assert clear_bookings(engine) == 1
    assert count(engine, Booking) == 0
    assert count(engine, Document) == 1
