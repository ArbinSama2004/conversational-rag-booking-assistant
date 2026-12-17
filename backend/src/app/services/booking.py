"""Interview booking over multiple chat turns.

The LLM only *reads* the message and proposes field values. Python decides
whether the values are valid, and nothing is saved until the user says "yes".
"""

import datetime as dt
import re
from dataclasses import dataclass

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import Engine

from app.infrastructure.llm import LLM
from app.infrastructure.redis import ChatMemory
from app.repositories import booking_repository
from app.schemas.booking import BookingDraft, BookingExtraction

BOOKING_WORDS = re.compile(r"\b(book|schedul|interview|appointment|reserv)", re.IGNORECASE)
DATE_HINT = re.compile(
    r"\d|\b(today|tomorrow|next|mon|tue|wed|thu|fri|sat|sun|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.IGNORECASE,
)
TIME_HINT = re.compile(r"\d|\b(noon|midday|midnight)\b", re.IGNORECASE)

CONFIRM_WORDS = {"yes", "y", "confirm"}
CANCEL_WORDS = {"cancel", "cancel booking"}

SYSTEM_PROMPT = """You extract interview booking details from one user message.
Today is {today}.
- intent: "booking" if the user wants to book an interview or is giving or changing \
booking details. "question" if the user is asking for information.
- Fill a field only if it is stated in the message. Otherwise use null. Never invent values.
- date must be YYYY-MM-DD. time must be HH:MM in 24-hour format.
Details collected so far: {draft}"""

_email_adapter: TypeAdapter[str] = TypeAdapter(EmailStr)


@dataclass(frozen=True)
class BookingReply:
    answer: str
    booking_id: int | None = None


def merge_extraction(
    draft: BookingDraft, extraction: BookingExtraction, message: str, today: dt.date
) -> tuple[BookingDraft, list[str]]:
    """Return a new draft with the valid extracted values, plus any validation errors.

    Small models sometimes invent values, so each one must be supported by the message.
    """
    updates: dict[str, object] = {}
    errors: list[str] = []
    lowered = message.lower()

    name = (extraction.name or "").strip()
    if name and name.lower() in lowered:
        updates["name"] = name

    email = (extraction.email or "").strip()
    if email and email.lower() in lowered:
        try:
            updates["email"] = _email_adapter.validate_python(email)
        except ValidationError:
            errors.append(f"'{email}' is not a valid email address.")

    without_email = lowered.replace(email.lower(), "") if email else lowered
    if extraction.date and DATE_HINT.search(without_email):
        try:
            date = dt.date.fromisoformat(extraction.date)
        except ValueError:
            errors.append("I couldn't understand the date. Please use YYYY-MM-DD.")
        else:
            if date < today:
                errors.append(f"{date} is in the past. Please choose a future date.")
            else:
                updates["date"] = date

    if extraction.time and TIME_HINT.search(without_email):
        try:
            updates["time"] = dt.time.fromisoformat(extraction.time).replace(tzinfo=None)
        except ValueError:
            errors.append("I couldn't understand the time. Please use HH:MM, e.g. 14:30.")

    return draft.model_copy(update=updates), errors


class BookingService:
    def __init__(self, llm: LLM, memory: ChatMemory, engine: Engine) -> None:
        self._llm = llm
        self._memory = memory
        self._engine = engine

    def handle(self, session_id: str, message: str, now: dt.datetime) -> BookingReply | None:
        """Process a booking-related message. Return None if it should go to RAG instead."""
        draft = self._memory.get_draft(session_id)
        if draft is None and not BOOKING_WORDS.search(message):
            return None

        if draft is not None:
            command = message.lower().strip(" .!")
            if command in CANCEL_WORDS:
                self._memory.clear_draft(session_id)
                return BookingReply("Okay, I cancelled the booking request.")
            if command in CONFIRM_WORDS and not draft.missing_fields():
                return self._confirm(session_id, draft, now)

        current = draft or BookingDraft()
        extraction = self._llm.extract(
            BookingExtraction,
            SYSTEM_PROMPT.format(
                today=now.strftime("%Y-%m-%d (%A)"), draft=current.model_dump_json()
            ),
            message,
        )
        if draft is None and extraction.intent == "question":
            return None

        updated, errors = merge_extraction(current, extraction, message, now.date())
        if extraction.intent == "question" and updated == current and not errors:
            return None

        self._memory.save_draft(session_id, updated)
        return BookingReply(" ".join([*errors, _next_prompt(updated)]))

    def _confirm(self, session_id: str, draft: BookingDraft, now: dt.datetime) -> BookingReply:
        assert draft.date is not None and draft.time is not None
        if dt.datetime.combine(draft.date, draft.time) <= now:
            self._memory.save_draft(session_id, draft.model_copy(update={"time": None}))
            return BookingReply("That time has already passed. Please give a later time.")

        booking_id = booking_repository.save_booking(self._engine, session_id, draft)
        self._memory.clear_draft(session_id)
        return BookingReply(f"Your interview is booked. Booking ID: {booking_id}.", booking_id)


def _next_prompt(draft: BookingDraft) -> str:
    missing = draft.missing_fields()
    if missing:
        return f"To book your interview, please provide your {', '.join(missing)}."
    assert draft.date is not None and draft.time is not None
    return (
        "Please check your interview details:\n"
        f"- Name: {draft.name}\n"
        f"- Email: {draft.email}\n"
        f"- Date: {draft.date:%A, %Y-%m-%d}\n"
        f"- Time: {draft.time:%H:%M}\n"
        "Reply 'yes' to confirm, 'cancel' to stop, or tell me what to change."
    )
