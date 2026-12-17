from io import BytesIO
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from qdrant_client import QdrantClient
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.repositories.vector_store import VectorStore


def upload(client: TestClient, name: str, content: bytes, strategy: str = "recursive") -> Response:
    return client.post(
        "/api/v1/documents",
        files={"file": (name, content)},
        data={"chunking_strategy": strategy},
    )


def make_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_txt_is_stored_in_qdrant_and_sql(
    client: TestClient, qdrant: QdrantClient, engine: Engine, strategy: str
) -> None:
    response = upload(client, "notes.txt", b"Python is a language. " * 30, strategy)

    assert response.status_code == 201
    body = response.json()
    assert body["chunking_strategy"] == strategy
    assert body["chunk_count"] > 1
    assert qdrant.count("test").count == body["chunk_count"]
    with Session(engine) as session:
        assert session.get(Document, body["id"]) is not None


def test_pdf_text_is_extracted(client: TestClient, qdrant: QdrantClient) -> None:
    response = upload(client, "sample.pdf", make_pdf("Hello from a PDF"))

    assert response.status_code == 201
    points, _ = qdrant.scroll("test")
    assert points[0].payload is not None
    assert "Hello from a PDF" in points[0].payload["text"]


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("image.png", b"data", 415),
        ("empty.txt", b"", 422),
        ("blank.txt", b"   \n ", 422),
        ("latin.txt", b"\xff\xfe\xfa", 422),
        ("broken.pdf", b"not a pdf", 422),
        ("huge.txt", b"a" * (1024 * 1024 + 1), 413),
    ],
)
def test_invalid_uploads_are_rejected(
    client: TestClient, engine: Engine, name: str, content: bytes, status: int
) -> None:
    assert upload(client, name, content).status_code == status
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_unknown_strategy_is_rejected(client: TestClient) -> None:
    assert upload(client, "a.txt", b"text", "semantic").status_code == 422


def test_embedding_failure_returns_503_and_saves_nothing(
    client: TestClient, engine: Engine, vector_store: VectorStore
) -> None:
    with patch.object(vector_store, "_embeddings") as embeddings:
        embeddings.embed_documents.side_effect = ConnectionError("refused")
        assert upload(client, "a.txt", b"text").status_code == 503
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_vectors_are_removed_if_metadata_save_fails(
    client: TestClient, qdrant: QdrantClient
) -> None:
    with (
        patch(
            "app.repositories.document_repository.save_document",
            side_effect=RuntimeError("disk full"),
        ),
        pytest.raises(RuntimeError),
    ):
        upload(client, "a.txt", b"some text")
    assert qdrant.count("test").count == 0
