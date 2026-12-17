"""Importing this package registers every table on Base.metadata."""

from app.models.base import Base
from app.models.booking import Booking
from app.models.document import Document

__all__ = ["Base", "Booking", "Document"]
