"""Persistence operations for bookings."""

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.models.booking import Booking
from app.schemas.booking import BookingDraft


def save_booking(engine: Engine, session_id: str, draft: BookingDraft) -> int:
    with Session(engine) as session:
        booking = Booking(session_id=session_id, **draft.model_dump())
        session.add(booking)
        session.commit()
        return booking.id


def get_booking(engine: Engine, session_id: str, booking_id: int) -> Booking | None:
    """Return the booking only if it belongs to this session."""
    with Session(engine) as session:
        booking = session.get(Booking, booking_id)
        if booking is None or booking.session_id != session_id:
            return None
        return booking


def list_bookings(engine: Engine, session_id: str) -> list[Booking]:
    with Session(engine) as session:
        statement = select(Booking).where(Booking.session_id == session_id).order_by(Booking.id)
        return list(session.scalars(statement))


def delete_booking(engine: Engine, session_id: str, booking_id: int) -> bool:
    """Delete the booking if it belongs to this session. Return whether it existed."""
    with Session(engine) as session:
        booking = session.get(Booking, booking_id)
        if booking is None or booking.session_id != session_id:
            return False
        session.delete(booking)
        session.commit()
        return True


def find_by_email(engine: Engine, email: str) -> Booking | None:
    """Return the earliest booking made with this email in any session, ignoring letter case."""
    with Session(engine) as session:
        statement = (
            select(Booking).where(func.lower(Booking.email) == email.lower()).order_by(Booking.id)
        )
        return session.scalars(statement).first()
