from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import Container, get_container
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest, container: Annotated[Container, Depends(get_container)]
) -> ChatResponse:
    return container.chat.respond(request)
