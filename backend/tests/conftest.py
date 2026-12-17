"""Fixtures. Tests need no running services: Qdrant is in-memory, Redis and the models are fakes."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient
from sqlalchemy import Engine

from app.api.dependencies import Container
from app.core.config import Settings
from app.infrastructure.database import create_db_engine
from app.infrastructure.redis import ChatMemory
from app.main import app
from app.repositories.vector_store import VectorStore
from app.schemas.booking import BookingExtraction
from app.services.booking import BookingService
from app.services.rag import ChatService, RAGService


class FakeRedis:
    """Implements only the handful of Redis commands that ChatMemory uses."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        return list(self.data.get(key, []))

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str, ex: int) -> None:
        self.data[key] = value

    def delete(self, key: str) -> None:
        self.data.pop(key, None)

    def pipeline(self) -> "FakeRedis":
        return self

    def rpush(self, key: str, *values: str) -> None:
        self.data.setdefault(key, []).extend(values)

    def ltrim(self, key: str, start: int, end: int) -> None:
        self.data[key] = self.data[key][start:]

    def expire(self, key: str, ttl: int) -> None:
        pass

    def execute(self) -> None:
        pass


class FakeLLM:
    """Records prompts and returns whatever the test queued up."""

    def __init__(self) -> None:
        self.replies: list[str] = []
        self.extractions: list[BookingExtraction] = []
        self.prompts: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.replies.pop(0)

    def extract(self, schema: type, system: str, user: str) -> BookingExtraction:
        return self.extractions.pop(0)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedding_dim=32,
        chunk_size=100,
        chunk_overlap=20,
        max_file_size_mb=1,
    )


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    yield engine
    engine.dispose()


@pytest.fixture
def qdrant() -> Iterator[QdrantClient]:
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def vector_store(qdrant: QdrantClient, settings: Settings) -> VectorStore:
    return VectorStore(qdrant, DeterministicFakeEmbedding(size=32), "test", 32)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def memory() -> ChatMemory:
    return ChatMemory(FakeRedis(), ttl_seconds=60, max_messages=4)  # type: ignore[arg-type]


@pytest.fixture
def client(
    settings: Settings,
    engine: Engine,
    vector_store: VectorStore,
    llm: FakeLLM,
    memory: ChatMemory,
) -> TestClient:
    chat = ChatService(
        memory,
        BookingService(llm, memory, engine),  # type: ignore[arg-type]
        RAGService(llm, vector_store, top_k=3),  # type: ignore[arg-type]
    )
    app.state.container = Container(settings, engine, vector_store, chat)
    # Not used as a context manager on purpose: that would run the real lifespan.
    return TestClient(app)
