import datetime as dt

from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    filename: Mapped[str]
    chunking_strategy: Mapped[str]
    chunk_count: Mapped[int]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now())
