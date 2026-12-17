import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field


class BookingDraft(BaseModel):
    """Booking details collected so far in a conversation."""

    name: str | None = None
    email: str | None = None
    date: dt.date | None = None
    time: dt.time | None = None

    def missing_fields(self) -> list[str]:
        return [field for field, value in self if value is None]


class BookingExtraction(BaseModel):
    """Raw output of the LLM. It is untrusted until validated by the booking service."""

    intent: Literal["booking", "question"]
    name: str | None = None
    email: str | None = None
    date: str | None = Field(default=None, description="YYYY-MM-DD")
    time: str | None = Field(default=None, description="HH:MM, 24-hour clock")
