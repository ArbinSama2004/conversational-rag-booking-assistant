"""Persistence operations for bookings."""

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.models.booking import Booking
from app.schemas.booking import BookingDraft


def save_booking(engine: Engine, session_id: str, draft: BookingDraft) -> int:
    with Session(engine) as session:
        booking = Booking(session_id=session_id, **draft.model_dump())
        session.add(booking)
        session.commit()
        return booking.id
