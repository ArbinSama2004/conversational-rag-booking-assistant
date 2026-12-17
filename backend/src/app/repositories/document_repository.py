"""Persistence operations for document metadata."""

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.models.document import Document


def save_document(
    engine: Engine, document_id: str, filename: str, strategy: str, chunk_count: int
) -> Document:
    with Session(engine, expire_on_commit=False) as session:
        document = Document(
            id=document_id,
            filename=filename,
            chunking_strategy=strategy,
            chunk_count=chunk_count,
        )
        session.add(document)
        session.commit()
        session.refresh(document)
        return document
