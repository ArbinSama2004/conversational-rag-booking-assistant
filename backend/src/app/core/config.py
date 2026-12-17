from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables or the root .env file."""

    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dim: int = 768
    # Context window Ollama allocates for the embedding model. Without this, qwen3-embedding
    # loads with its 32k maximum and reserves several GB for the KV cache. A chunk of
    # CHUNK_SIZE characters is only a few hundred tokens, so 4096 is plenty.
    embedding_num_ctx: int = 4096
    # Task prefixes added to text before embedding. These are the nomic-embed-text ones;
    # other models need different values (see .env.example).
    embedding_document_prefix: str = "search_document: "
    embedding_query_prefix: str = "search_query: "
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

    @field_validator("embedding_document_prefix", "embedding_query_prefix")
    @classmethod
    def _expand_newlines(cls, value: str) -> str:
        """A .env value is one line, so let it spell a line break as \\n."""
        return value.replace("\\n", "\n")


@lru_cache
def get_settings() -> Settings:
    return Settings()
