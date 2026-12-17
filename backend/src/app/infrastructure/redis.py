"""Per-session chat history and booking draft, stored in Redis with a TTL."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

from redis import Redis, RedisError

from app.core.exceptions import ServiceUnavailableError
from app.schemas.booking import BookingDraft
from app.schemas.chat import ChatMessage


@contextmanager
def _redis_errors_as_503() -> Generator[None, None, None]:
    try:
        yield
    except RedisError as exc:
        raise ServiceUnavailableError(f"Redis request failed: {exc}") from exc


class ChatMemory:
    def __init__(self, client: Redis, ttl_seconds: int, max_messages: int) -> None:
        self._client = client
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    def get_history(self, session_id: str) -> list[ChatMessage]:
        with _redis_errors_as_503():
            items = cast(list[str], self._client.lrange(f"chat:{session_id}:history", 0, -1))
        return [ChatMessage.model_validate_json(item) for item in items]

    def add_turn(self, session_id: str, user_message: str, answer: str) -> None:
        key = f"chat:{session_id}:history"
        messages = [
            ChatMessage(role="user", content=user_message),
            ChatMessage(role="assistant", content=answer),
        ]
        with _redis_errors_as_503():
            pipe = self._client.pipeline()
            pipe.rpush(key, *(m.model_dump_json() for m in messages))
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            pipe.execute()

    def get_draft(self, session_id: str) -> BookingDraft | None:
        with _redis_errors_as_503():
            value = cast(str | None, self._client.get(f"chat:{session_id}:booking"))
        return BookingDraft.model_validate_json(value) if value else None

    def save_draft(self, session_id: str, draft: BookingDraft) -> None:
        with _redis_errors_as_503():
            self._client.set(f"chat:{session_id}:booking", draft.model_dump_json(), ex=self._ttl)

    def clear_draft(self, session_id: str) -> None:
        with _redis_errors_as_503():
            self._client.delete(f"chat:{session_id}:booking")
