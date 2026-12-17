from langchain_ollama import OllamaEmbeddings

from app.core.config import Settings
from app.infrastructure.embeddings import create_embeddings


def test_embedding_context_window_is_limited() -> None:
    settings = Settings(_env_file=None, embedding_num_ctx=1024)  # type: ignore[call-arg]
    embeddings = create_embeddings(settings)
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.num_ctx == 1024


def test_default_model_and_context_window() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.embedding_dim == 768
    assert settings.embedding_num_ctx == 2048
