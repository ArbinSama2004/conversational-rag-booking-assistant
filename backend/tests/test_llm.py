import pytest

from app.core.exceptions import ServiceUnavailableError
from app.infrastructure.llm import LLM
from app.schemas.booking import BookingExtraction

# Port 9 (discard) has no listener, so this exercises the real client's failure path.
UNREACHABLE = LLM("qwen2.5:1.5b", "http://127.0.0.1:9", timeout=1)


def test_generate_when_ollama_is_down() -> None:
    with pytest.raises(ServiceUnavailableError):
        UNREACHABLE.generate("system", "user")


def test_extract_when_ollama_is_down() -> None:
    with pytest.raises(ServiceUnavailableError):
        UNREACHABLE.extract(BookingExtraction, "system", "user")
