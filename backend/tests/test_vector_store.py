import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from qdrant_client import QdrantClient

from app.core.exceptions import ServiceUnavailableError
from app.repositories.vector_store import VectorStore


class RecordingEmbeddings(Embeddings):
    """Embeds with a deterministic fake and remembers every text it was given."""

    def __init__(self, size: int) -> None:
        self._inner = DeterministicFakeEmbedding(size=size)
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return self._inner.embed_query(text)


def make_store(
    qdrant: QdrantClient, embeddings: Embeddings, dim: int, **kwargs: str
) -> VectorStore:
    return VectorStore(qdrant, embeddings, "test", dim, **kwargs)


def test_prefixes_are_configurable(qdrant: QdrantClient) -> None:
    embeddings = RecordingEmbeddings(8)
    store = make_store(qdrant, embeddings, 8, document_prefix="", query_prefix="Query: ")
    store.add("d1", "a.txt", ["hello"])
    store.search("what?", 1)
    assert embeddings.texts == ["hello", "Query: what?"]


def test_old_collection_with_other_dimension_gives_a_clear_error(qdrant: QdrantClient) -> None:
    make_store(qdrant, DeterministicFakeEmbedding(size=8), 8).add("d1", "a.txt", ["x"])

    new_store = make_store(qdrant, DeterministicFakeEmbedding(size=16), 16)
    with pytest.raises(ServiceUnavailableError, match="make reset-documents"):
        new_store.add("d2", "b.txt", ["y"])
    with pytest.raises(ServiceUnavailableError, match="make reset-documents"):
        new_store.search("y", 1)


def test_dim_setting_that_differs_from_the_model_gives_a_clear_error(qdrant: QdrantClient) -> None:
    store = make_store(qdrant, DeterministicFakeEmbedding(size=16), 8)
    with pytest.raises(ServiceUnavailableError, match="EMBEDDING_DIM=16"):
        store.add("d1", "a.txt", ["x"])
    assert not qdrant.collection_exists("test")


def test_env_prefix_can_contain_a_line_break() -> None:
    from app.core.config import Settings

    settings = Settings(_env_file=None, embedding_query_prefix="Instruct: x\\nQuery: ")  # type: ignore[call-arg]
    assert settings.embedding_query_prefix == "Instruct: x\nQuery: "
