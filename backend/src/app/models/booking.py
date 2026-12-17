import datetime as dt

from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class Booking(Base):
    __tablename__ = "bookings"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(index=True)
    name: Mapped[str]
    email: Mapped[str]
    date: Mapped[dt.date]
    time: Mapped[dt.time]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now())
