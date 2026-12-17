from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.dependencies import build_container
from app.api.routes import chat, documents
from app.core.config import get_settings
from app.core.exceptions import AppError


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.container = build_container(get_settings())
    yield


app = FastAPI(title="RAG Backend", version="0.1.0", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send anyone who opens the bare URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.exception_handler(AppError)
async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
