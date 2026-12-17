"""Builds the shared services once and exposes them to the routes."""

from dataclasses import dataclass

from fastapi import Request
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy import Engine

from app.core.config import Settings
from app.infrastructure.database import create_db_engine
from app.infrastructure.embeddings import create_embeddings
from app.infrastructure.llm import LLM
from app.infrastructure.redis import ChatMemory
from app.repositories.vector_store import VectorStore
from app.services.booking import BookingService
from app.services.rag import ChatService, RAGService


@dataclass(frozen=True)
class Container:
    settings: Settings
    engine: Engine
    vector_store: VectorStore
    chat: ChatService


def build_container(settings: Settings) -> Container:
    engine = create_db_engine(settings.database_url)
    embeddings = create_embeddings(settings)
    vector_store = VectorStore(
        QdrantClient(url=settings.qdrant_url, check_compatibility=False),
        embeddings,
        settings.qdrant_collection,
        settings.embedding_dim,
        settings.embedding_document_prefix,
        settings.embedding_query_prefix,
    )
    redis = Redis.from_url(
        settings.redis_url, decode_responses=True, socket_timeout=5, socket_connect_timeout=5
    )
    memory = ChatMemory(redis, settings.session_ttl_seconds, settings.history_max_messages)
    llm = LLM(settings.llm_model, settings.ollama_base_url, settings.ollama_timeout)
    chat = ChatService(
        memory,
        BookingService(llm, memory, engine),
        RAGService(llm, vector_store, settings.top_k, settings.min_score),
    )
    return Container(settings, engine, vector_store, chat)


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container
