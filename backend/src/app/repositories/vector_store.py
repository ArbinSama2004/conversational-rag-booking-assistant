"""Persistence operations for Qdrant, including embedding the text."""

import uuid
from collections.abc import Generator
from contextlib import contextmanager

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from app.core.exceptions import ServiceUnavailableError
from app.schemas.chat import Source

# nomic-embed-text is trained with these task prefixes; retrieval is worse without them.
# Other embedding models want different ones, so both are settings (see .env.example).
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


@contextmanager
def _unavailable_as_503(service: str) -> Generator[None, None, None]:
    try:
        yield
    except Exception as exc:
        raise ServiceUnavailableError(f"{service} request failed: {exc}") from exc


class VectorStore:
    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        collection: str,
        dim: int,
        document_prefix: str = DOCUMENT_PREFIX,
        query_prefix: str = QUERY_PREFIX,
    ) -> None:
        self._client = client
        self._embeddings = embeddings
        self._collection = collection
        self._dim = dim
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix

    def _check_dimension(self, vector: list[float]) -> None:
        if len(vector) != self._dim:
            raise ServiceUnavailableError(
                f"The embedding model returns {len(vector)} dimensions but EMBEDDING_DIM is "
                f"{self._dim}. Set EMBEDDING_DIM={len(vector)} in .env and restart."
            )

    def _ensure_collection(self) -> None:
        with _unavailable_as_503("Qdrant"):
            if not self._client.collection_exists(self._collection):
                self._client.create_collection(
                    self._collection,
                    vectors_config=models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    ),
                )
                return
            vectors = self._client.get_collection(self._collection).config.params.vectors
        if isinstance(vectors, models.VectorParams) and vectors.size != self._dim:
            raise ServiceUnavailableError(
                f"Qdrant collection '{self._collection}' stores {vectors.size}-dimensional "
                f"vectors but the embedding model uses {self._dim}. The embedding model was "
                "changed: run 'make reset-documents' and upload your documents again."
            )

    def add(self, document_id: str, filename: str, chunks: list[str]) -> None:
        with _unavailable_as_503("Ollama embedding"):
            vectors = self._embeddings.embed_documents(
                [self._document_prefix + chunk for chunk in chunks]
            )
        self._check_dimension(vectors[0])
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self._ensure_collection()
        with _unavailable_as_503("Qdrant"):
            self._client.upsert(self._collection, points=points, wait=True)

    def search(self, query: str, limit: int) -> list[Source]:
        with _unavailable_as_503("Ollama embedding"):
            vector = self._embeddings.embed_query(self._query_prefix + query)
        self._check_dimension(vector)
        self._ensure_collection()
        with _unavailable_as_503("Qdrant"):
            result = self._client.query_points(
                self._collection, query=vector, limit=limit, with_payload=True
            )
        return [
            Source.model_validate({**(point.payload or {}), "score": point.score})
            for point in result.points
        ]

    def delete_document(self, document_id: str) -> None:
        with _unavailable_as_503("Qdrant"):
            self._client.delete(
                self._collection,
                points_selector=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id", match=models.MatchValue(value=document_id)
                        )
                    ]
                ),
            )
