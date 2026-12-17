import pytest

from app.schemas.document import ChunkingStrategy
from app.services.ingestion import chunk_text


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_chunks_respect_size_limit(strategy: ChunkingStrategy) -> None:
    chunks = chunk_text("some words in a sentence. " * 100, strategy, 100, 20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_fixed_cuts_at_exact_size() -> None:
    chunks = chunk_text("a" * 250, ChunkingStrategy.FIXED, 100, 0)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]


def test_recursive_keeps_paragraphs_whole() -> None:
    first, second = "alpha " * 10, "bravo " * 10
    chunks = chunk_text(f"{first}\n\n{second}", ChunkingStrategy.RECURSIVE, 80, 0)
    assert chunks == [first.strip(), second.strip()]
