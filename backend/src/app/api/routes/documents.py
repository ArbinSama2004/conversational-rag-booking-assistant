from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile, status

from app.api.dependencies import Container, get_container
from app.models.document import Document
from app.schemas.document import ChunkingStrategy, DocumentResponse
from app.services.ingestion import ingest_document

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: Annotated[UploadFile, File()],
    container: Annotated[Container, Depends(get_container)],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.RECURSIVE,
) -> Document:
    # Read one byte past the limit: enough to detect an oversized file without loading all of it.
    content = file.file.read(container.settings.max_file_size_mb * 1024 * 1024 + 1)
    return ingest_document(
        file.filename or "",
        content,
        chunking_strategy,
        container.settings,
        container.vector_store,
        container.engine,
    )
