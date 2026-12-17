from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables or the root .env file."""

    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:1.5b"
    embedding_model: str = "nomic-embed-text:latest"
    embedding_dim: int = 768
    ollama_timeout: float = 120.0

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 3600
    history_max_messages: int = 10

    database_url: str = "sqlite:///./app.db"

    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 4
    # Cosine score below which a retrieved chunk is ignored. Tune against your own documents.
    min_score: float = 0.5
    max_file_size_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
