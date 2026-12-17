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
from app.models.booking import Booking
from app.repositories import booking_repository
from app.schemas.booking import BookingDraft, BookingExtraction

_ACTION = r"(?:book(?:ed|ing)?|schedul(?:e|ed|ing)|arrang(?:e|ed|ing)|set(?:ting)? up)"
INTERVIEW_REQUEST = re.compile(
    rf"\b{_ACTION}\b[^.?!\n]*\binterview\b"
    rf"|\binterview\b[^.?!\n]*\b(?:{_ACTION}|appointment|slot)\b",
    re.IGNORECASE,
)
# Anchored to the start, so "How do I book a flight under this policy?" still reaches RAG.
UNSUPPORTED_REQUEST = re.compile(
    r"^\s*(?:(?:please|can you|could you|help me|i want to|i need to|i'd like to|"
    r"i would like to)\s+)*(?:book|reserve)\b(?:\s+\w+){0,3}?\s+"
    r"(?:flights?|hotels?|tickets?|tables?|taxis?|cabs?)\b",
    re.IGNORECASE,
)
UNSUPPORTED_REPLY = "I can only book interviews or answer questions about your documents."

# Messages about an interview that is already booked. These are checked before
# INTERVIEW_REQUEST, because "when was my interview booked" also contains "interview" + "booked".
_SAVED_COMMAND = r"\b(?:cancel|when|what|which|show|check|status|details?)\b"
BOOKING_ID = re.compile(r"\bbooking\s*(?:id|no\.?|number)?\s*[:#]?\s*(\d+)\b", re.IGNORECASE)
SAVED_COMMAND = re.compile(_SAVED_COMMAND, re.IGNORECASE)
# "booking id 5" is unambiguous, so it needs no command word ("can you provide info on ...").
EXPLICIT_BOOKING_ID = re.compile(
    r"\bbooking\s*(?:id|no\.?|number|#)\s*[:#]?\s*(\d+)\b", re.IGNORECASE
)
CANCEL_REQUEST = re.compile(r"\bcancel\b", re.IGNORECASE)
# Anchored to a question word, so "book my interview for Friday" is still a new booking.
BOOKING_LOOKUP = re.compile(
    r"^\s*(?:(?:please|can you|could you|tell me)\s+)*"
    r"(?:when|what|which|show|list|check|status|details?|do i have)\b"
    r"[^.?!\n]*\b(?:my\s+(?:interviews?|bookings?)|booking\s*id)\b",
    re.IGNORECASE,
)
MY_BOOKING = re.compile(r"\bmy\s+(?:interviews?|bookings?)\b", re.IGNORECASE)
FIELD_CHANGE = re.compile(r"\b(?:change|update)\b.*\b(?:name|email|date|time)\b", re.IGNORECASE)

# A bare number is never enough: "booking ID 3" must not count as a date or a time.
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE_HINT = re.compile(
    r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    rf"|{_DAY}\s+(?:of\s+)?{_MONTH}|{_MONTH}\.?\s+{_DAY}"
    r"|the\s+\d{1,2}(?:st|nd|rd|th)"
    r"|today|tomorrow|next\s+week"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
TIME_HINT = re.compile(
    r"\b(?:\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.|o'clock)|at\s+\d{1,2}"
    r"|noon|midday|midnight)(?!\w)",
    re.IGNORECASE,
)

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
        if UNSUPPORTED_REQUEST.search(message):
            return BookingReply(UNSUPPORTED_REPLY)

        if draft is not None:
            command = message.lower().strip(" .!")
            if command in CANCEL_WORDS:
                self._memory.clear_draft(session_id)
                return BookingReply("Okay, I cancelled the booking request.")
            if command in CONFIRM_WORDS and not draft.missing_fields():
                return self._confirm(session_id, draft, now)
            if command in CONFIRM_WORDS | {"no", "n"}:
                return BookingReply(_next_prompt(draft))

        saved = self._handle_saved_booking(session_id, message, has_draft=draft is not None)
        if saved is not None:
            return saved

        is_interview_request = bool(INTERVIEW_REQUEST.search(message))
        if draft is None and not is_interview_request:
            return None

        current = draft or BookingDraft()
        extraction = self._llm.extract(
            BookingExtraction,
            SYSTEM_PROMPT.format(
                today=now.strftime("%Y-%m-%d (%A)"), draft=current.model_dump_json()
            ),
            message,
        )
        if extraction.intent == "question":
            if draft is None or message.rstrip().endswith("?"):
                return None
            # A name "found" in a question is usually just some other noun.
            extraction = extraction.model_copy(update={"name": None})

        # Merging into an empty draft shows what this message alone contributed,
        # even when the user repeats a value that is already saved.
        found, errors = merge_extraction(BookingDraft(), extraction, message, now.date())
        valid_values = found.model_dump(exclude_none=True)
        is_booking_talk = is_interview_request or bool(FIELD_CHANGE.search(message))
        if not valid_values and not errors and not is_booking_talk:
            return None

        updated = current.model_copy(update=valid_values)

        self._memory.save_draft(session_id, updated)
        return BookingReply(" ".join([*errors, _next_prompt(updated)]))

    def _handle_saved_booking(
        self, session_id: str, message: str, *, has_draft: bool
    ) -> BookingReply | None:
        """Look up or cancel a booking that was already confirmed. Return None if not about one."""
        wants_cancel = bool(CANCEL_REQUEST.search(message))
        match = EXPLICIT_BOOKING_ID.search(message)
        if match is None and SAVED_COMMAND.search(message):
            match = BOOKING_ID.search(message)
        if match:
            booking_id = int(match.group(1))
            booking = booking_repository.get_booking(self._engine, session_id, booking_id)
            if booking is None:
                return BookingReply(f"I couldn't find booking {booking_id} in this conversation.")
            if wants_cancel:
                booking_repository.delete_booking(self._engine, session_id, booking_id)
                return BookingReply(f"Booking {booking_id} is cancelled.")
            return BookingReply(_describe(booking), booking.id)

        if wants_cancel and MY_BOOKING.search(message):
            if has_draft:  # the draft is what the user is working on right now
                self._memory.clear_draft(session_id)
                return BookingReply("Okay, I cancelled the booking request.")
            return self._booking_list(session_id, "cancel")
        if BOOKING_LOOKUP.search(message):
            return self._booking_list(session_id, "look up")
        return None

    def _booking_list(self, session_id: str, action: str) -> BookingReply:
        bookings = booking_repository.list_bookings(self._engine, session_id)
        if not bookings:
            return BookingReply("You have no booked interviews in this conversation.")
        lines = "\n".join(f"- {_describe(b)}" for b in bookings)
        if action == "cancel":
            hint = f"Say e.g. 'cancel booking {bookings[-1].id}'."
            return BookingReply(f"Which booking should I cancel?\n{lines}\n{hint}")
        return BookingReply(f"Your booked interviews:\n{lines}")

    def _confirm(self, session_id: str, draft: BookingDraft, now: dt.datetime) -> BookingReply:
        assert draft.date is not None and draft.time is not None
        if dt.datetime.combine(draft.date, draft.time) <= now:
            self._memory.save_draft(session_id, draft.model_copy(update={"time": None}))
            return BookingReply("That time has already passed. Please give a later time.")

        booking_id = booking_repository.save_booking(self._engine, session_id, draft)
        self._memory.clear_draft(session_id)
        return BookingReply(f"Your interview is booked. Booking ID: {booking_id}.", booking_id)


def _describe(booking: Booking) -> str:
    return (
        f"Booking ID {booking.id}: {booking.name}, {booking.date:%A, %Y-%m-%d} at "
        f"{booking.time:%H:%M} (booked {booking.created_at:%Y-%m-%d %H:%M})"
    )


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
