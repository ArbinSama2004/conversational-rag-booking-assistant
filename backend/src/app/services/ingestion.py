"""Document ingestion: extract text, chunk it, embed and store it, save metadata."""

import logging
import uuid
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TextSplitter,
)
from pypdf import PdfReader
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.exceptions import (
    FileTooLargeError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from app.models.document import Document
from app.repositories import document_repository
from app.repositories.vector_store import VectorStore
from app.schemas.document import ChunkingStrategy

logger = logging.getLogger(__name__)


def extract_text(filename: str, content: bytes) -> str:
    """Return the text of a .pdf or .txt file, or raise if there is none."""
    extension = Path(filename).suffix.lower()
    if extension == ".txt":
        text = _read_txt(content)
    elif extension == ".pdf":
        text = _read_pdf(content)
    else:
        raise UnsupportedFileTypeError("Only .pdf and .txt files are supported.")

    if not text.strip():
        raise UnreadableDocumentError(
            "No text found in the file. It may be empty or a scanned PDF."
        )
    return text


def _read_txt(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnreadableDocumentError("Text files must be UTF-8 encoded.") from exc


def _read_pdf(content: bytes) -> str:
    # pypdf can raise many different exception types on malformed input.
    try:
        reader = PdfReader(BytesIO(content))
        return "\n\n".join(page.extract_text() for page in reader.pages)
    except Exception as exc:
        raise UnreadableDocumentError(
            "Could not read the PDF. It may be corrupted or password protected."
        ) from exc


def chunk_text(
    text: str, strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Split text into overlapping chunks.

    fixed:     cuts every `chunk_size` characters, even in the middle of a word.
    recursive: tries paragraph, then line, then word boundaries before cutting.
    """
    splitter: TextSplitter
    match strategy:
        case ChunkingStrategy.FIXED:
            splitter = CharacterTextSplitter(
                separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        case ChunkingStrategy.RECURSIVE:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
    return splitter.split_text(text)


def ingest_document(
    filename: str,
    content: bytes,
    strategy: ChunkingStrategy,
    settings: Settings,
    vector_store: VectorStore,
    engine: Engine,
) -> Document:
    if len(content) > settings.max_file_size_mb * 1024 * 1024:
        raise FileTooLargeError(f"File exceeds the {settings.max_file_size_mb} MB limit.")

    text = extract_text(filename, content)
    chunks = chunk_text(text, strategy, settings.chunk_size, settings.chunk_overlap)

    document_id = str(uuid.uuid4())
    vector_store.add(document_id, filename, chunks)
    try:
        return document_repository.save_document(
            engine, document_id, filename, strategy, len(chunks)
        )
    except Exception:
        # Qdrant and SQLite do not share a transaction, so undo the first write by hand.
        logger.exception("Saving metadata failed; removing vectors for %s", document_id)
        vector_store.delete_document(document_id)
        raise
