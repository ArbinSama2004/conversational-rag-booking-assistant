from typing import TypeVar

from langchain_ollama import ChatOllama
from pydantic import BaseModel

from app.core.exceptions import ServiceUnavailableError

T = TypeVar("T", bound=BaseModel)


class LLM:
    """The two things the app needs from a model: free text and schema-shaped output."""

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        self._chat = ChatOllama(
            model=model, base_url=base_url, temperature=0, client_kwargs={"timeout": timeout}
        )

    def generate(self, system: str, user: str) -> str:
        try:
            response = self._chat.invoke([("system", system), ("human", user)])
        except Exception as exc:
            raise ServiceUnavailableError(f"Ollama request failed: {exc}") from exc
        return str(response.text).strip()

    def extract(self, schema: type[T], system: str, user: str) -> T:
        structured = self._chat.with_structured_output(schema, method="json_schema")
        try:
            result = structured.invoke([("system", system), ("human", user)])
        except Exception as exc:
            raise ServiceUnavailableError(f"Ollama structured request failed: {exc}") from exc
        return schema.model_validate(result)
