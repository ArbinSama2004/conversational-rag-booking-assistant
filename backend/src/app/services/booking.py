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
# One or more ids: "booking id 3", "booking id 1 2 and 3", "bookings 1, 2".
_ID_LIST = r"(\d+\b(?:\s*(?:,|and|&)?\s*\d+\b)*)"
BOOKING_ID = re.compile(
    rf"\bbookings?\s*(?:ids?|no\.?|numbers?)?\s*[:#]?\s*{_ID_LIST}", re.IGNORECASE
)
SAVED_COMMAND = re.compile(_SAVED_COMMAND, re.IGNORECASE)
# "booking id 5" is unambiguous, so it needs no command word ("can you provide info on ...").
EXPLICIT_BOOKING_ID = re.compile(
    rf"\bbookings?\s*(?:ids?|no\.?|numbers?|#)\s*[:#]?\s*{_ID_LIST}", re.IGNORECASE
)
# "tell me about all the bookings", "show my bookings", "list all interviews"
LIST_ALL_BOOKINGS = re.compile(
    r"^\s*(?:(?:please|can|could|would|you|kindly)\s+)*"
    r"(?:tell|show|list|view|see|give|provide|get|check|what|which|when|do|how)\b"
    r"[^.?!\n]*\b(?:all|every|my|our)\s+(?:the\s+)?(?:booked\s+)?"
    r"(?:bookings?|interviews?)\b(?!\s+(?:rounds?|process|questions?|stages?|tips|steps))",
    re.IGNORECASE,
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

_MONTH_NUMBER = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
ISO_DATE = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b(?:,?\s*(\d{{4}})\b)?", re.IGNORECASE
)
MONTH_DAY = re.compile(
    rf"\b({_MONTH})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*(?:am|pm|:))(?:,?\s*(\d{{4}})\b)?",
    re.IGNORECASE,
)
WEEKDAY = re.compile(rf"\b(?:next\s+|this\s+)?({'|'.join(_WEEKDAYS)})\b", re.IGNORECASE)
CLOCK_12H = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?m\.?(?!\w)", re.IGNORECASE)
CLOCK_24H = re.compile(r"(?<![\d:.\-/])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def parse_date(text: str, today: dt.date) -> dt.date | None:
    """Read a date from plain text without the LLM. Raise ValueError for an impossible date."""
    if match := ISO_DATE.search(text):
        return dt.date(*(int(g) for g in match.groups()))
    for pattern, day_first in ((DAY_MONTH, True), (MONTH_DAY, False)):
        if match := pattern.search(text):
            first, second, year_text = match.groups()
            day, month_name = (first, second) if day_first else (second, first)
            month = _MONTH_NUMBER[month_name.lower()[:3]]
            if year_text:
                return dt.date(int(year_text), month, int(day))
            date = dt.date(today.year, month, int(day))
            return date if date >= today else dt.date(today.year + 1, month, int(day))
    lowered = text.lower()
    if re.search(r"\bday\s+after\s+tomorrow\b", lowered):
        return today + dt.timedelta(days=2)
    if re.search(r"\btomorrow\b", lowered):
        return today + dt.timedelta(days=1)
    if re.search(r"\btoday\b", lowered):
        return today
    if match := WEEKDAY.search(lowered):
        ahead = (_WEEKDAYS.index(match.group(1)) - today.weekday()) % 7
        return today + dt.timedelta(days=ahead or 7)
    return None


def parse_time(text: str) -> dt.time | None:
    """Read a time of day ("10pm", "10:30 p.m.", "22:00", "noon") without the LLM."""
    text = ISO_DATE.sub(" ", text)
    if match := CLOCK_12H.search(text):
        hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        hour = hour % 12 + (12 if meridiem.lower() == "p" else 0)
        return dt.time(hour, minute)
    if match := CLOCK_24H.search(text):
        return dt.time(int(match.group(1)), int(match.group(2)))
    lowered = text.lower()
    if re.search(r"\b(?:noon|midday)\b", lowered):
        return dt.time(12, 0)
    if re.search(r"\bmidnight\b", lowered):
        return dt.time(0, 0)
    return None


# Small models often miss the name in "Asha Rai, asha@example.com, 2027-02-10, 3pm". When the
# message carries an email, a leading comma-separated chunk made only of letters is the name.
_NAME_WORDS = r"[^\W\d_][\w.'\-]*"
NAME_CHUNK = re.compile(rf"^{_NAME_WORDS}(?:\s+{_NAME_WORDS}){{0,3}}$")
NAME_STATEMENT = re.compile(
    rf"\b(?:my\s+name\s+is|name\s+is|name\s*:)\s*({_NAME_WORDS}(?:\s+{_NAME_WORDS}){{0,3}})",
    re.IGNORECASE,
)
EMAIL_IN_TEXT = re.compile(r"[^\s@,;]+@[^\s@,;]+")
# "book interview Sama" and "I want to schedule an interview for Sama" both start with a request.
BOOKING_PREFIX = re.compile(
    rf"^(?:please\s+)?(?:(?:i\s+(?:want|need|would\s+like)\s+to|can\s+you|could\s+you)\s+)?"
    rf"{_ACTION}\s+(?:an?\s+|my\s+|the\s+)?interview\b(?:\s+(?:for|with|on|as))?",
    re.IGNORECASE,
)
NOT_A_NAME = {
    "yes", "no", "y", "n", "ok", "okay", "sure", "hi", "hello", "hey", "thanks", "thank", "please",
    "confirm", "cancel", "today", "tomorrow", "book", "booking", "booked", "interview",
    "schedule", "scheduled", "arrange", "appointment", "slot", "want", "need", "would", "like",
    "can", "could", "i", "me", "my", "we", "is", "am", "the", "a", "an", "for", "to", "on", "at",
}  # fmt: skip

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


def guess_name(message: str) -> str | None:
    """Find a name without the LLM: "my name is X", or the first chunk before an email."""
    statement = NAME_STATEMENT.search(message)
    if statement:
        return statement.group(1).strip()
    if not EMAIL_IN_TEXT.search(message):
        return None
    first = re.split(r"[,;\n]", message, maxsplit=1)[0].strip()
    first = BOOKING_PREFIX.sub("", first).strip()
    if (
        NAME_CHUNK.match(first)
        and not NOT_A_NAME & set(first.lower().split())
        and not DATE_HINT.search(first)
        and not TIME_HINT.search(first)
    ):
        return first
    return None


def merge_extraction(
    draft: BookingDraft,
    extraction: BookingExtraction,
    message: str,
    today: dt.date,
    *,
    read_text: bool = True,
) -> tuple[BookingDraft, list[str]]:
    """Return a new draft with the valid extracted values, plus any validation errors.

    Small models sometimes invent or misconvert values ("10pm" -> 18:00), so the email, date and
    time are read from the text first, and the LLM's values are only a fallback. Every value must
    be supported by the message. `read_text=False` trusts only the LLM, for messages that are
    probably a question.
    """
    updates: dict[str, object] = {}
    errors: list[str] = []
    lowered = message.lower()

    name = (extraction.name or "").strip()
    if name and name.lower() not in lowered:
        name = ""
    guessed = guess_name(message)
    # Prefer the fuller guess if the LLM returned only part of the name ("Arbin" of "Arbin Sama").
    if guessed and guessed.lower() in lowered:
        if not name or name.lower() in guessed.lower():
            name = guessed
    if name:
        updates["name"] = name

    email = (extraction.email or "").strip()
    if read_text and (found_email := EMAIL_IN_TEXT.search(message)):
        email = found_email.group().strip(".,;:!?)(<>\"'")
    if email and email.lower() in lowered:
        try:
            updates["email"] = _email_adapter.validate_python(email)
        except ValidationError:
            errors.append(f"'{email}' is not a valid email address.")

    without_email = lowered.replace(email.lower(), "") if email else lowered
    date: dt.date | None = None
    date_error: str | None = None
    if read_text:
        try:
            date = parse_date(without_email, today)
        except ValueError:
            date_error = "I couldn't understand the date. Please use YYYY-MM-DD."
    if date is None and date_error is None and extraction.date:
        if DATE_HINT.search(without_email):
            try:
                date = dt.date.fromisoformat(extraction.date)
            except ValueError:
                date_error = "I couldn't understand the date. Please use YYYY-MM-DD."
    if date_error:
        errors.append(date_error)
    elif date is not None:
        if date < today:
            errors.append(f"{date} is in the past. Please choose a future date.")
        else:
            updates["date"] = date

    time = parse_time(without_email) if read_text else None
    if time is None and extraction.time and TIME_HINT.search(without_email):
        try:
            time = dt.time.fromisoformat(extraction.time).replace(tzinfo=None)
        except ValueError:
            errors.append("I couldn't understand the time. Please use HH:MM, e.g. 14:30.")
    if time is not None:
        updates["time"] = time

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
            asks = message.rstrip().endswith("?")
            # "I want to book an interview" is a booking whatever the LLM labels it: small
            # models often call it a question. A real question ends with "?".
            if asks or (draft is None and not is_interview_request):
                return None
            if draft is not None:
                # A name "found" in a question is usually just some other noun.
                extraction = extraction.model_copy(update={"name": None})

        # Merging into an empty draft shows what this message alone contributed,
        # even when the user repeats a value that is already saved.
        read_text = extraction.intent == "booking" or is_interview_request
        found, errors = merge_extraction(
            BookingDraft(), extraction, message, now.date(), read_text=read_text
        )
        valid_values = found.model_dump(exclude_none=True)
        is_booking_talk = is_interview_request or bool(FIELD_CHANGE.search(message))
        if not valid_values and not errors and not is_booking_talk:
            return None

        updated = current.model_copy(update=valid_values)
        if updated.email:
            existing = booking_repository.find_by_email(self._engine, updated.email)
            if existing is not None:
                errors.append(_already_booked(existing, session_id))
                updated = updated.model_copy(update={"email": None})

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
            ids = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", match.group(1))))
            return self._handle_booking_ids(session_id, ids, cancel=wants_cancel)
        if not wants_cancel and LIST_ALL_BOOKINGS.search(message):
            return self._booking_list(session_id, "look up")

        if wants_cancel and MY_BOOKING.search(message):
            if has_draft:  # the draft is what the user is working on right now
                self._memory.clear_draft(session_id)
                return BookingReply("Okay, I cancelled the booking request.")
            return self._booking_list(session_id, "cancel")
        if BOOKING_LOOKUP.search(message):
            return self._booking_list(session_id, "look up")
        return None

    def _handle_booking_ids(self, session_id: str, ids: list[int], *, cancel: bool) -> BookingReply:
        found: list[Booking] = []
        missing: list[int] = []
        for booking_id in ids:
            booking = booking_repository.get_booking(self._engine, session_id, booking_id)
            if booking is None:
                missing.append(booking_id)
            else:
                found.append(booking)

        lines: list[str] = []
        if cancel:
            for booking in found:
                booking_repository.delete_booking(self._engine, session_id, booking.id)
                lines.append(f"Booking {booking.id} is cancelled.")
        else:
            lines = [_describe(b) for b in found]
        lines += [f"I couldn't find booking {i} in this conversation." for i in missing]
        # A single booking is returned with its id, several are just listed.
        single = found[0].id if len(ids) == 1 and found else None
        return BookingReply("\n".join(lines), single)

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

        assert draft.email is not None
        existing = booking_repository.find_by_email(self._engine, draft.email)
        if existing is not None:
            self._memory.save_draft(session_id, draft.model_copy(update={"email": None}))
            reply = f"{_already_booked(existing, session_id)} Please give a different email."
            return BookingReply(reply, existing.id if existing.session_id == session_id else None)

        booking_id = booking_repository.save_booking(self._engine, session_id, draft)
        self._memory.clear_draft(session_id)
        return BookingReply(f"Your interview is booked. Booking ID: {booking_id}.", booking_id)


def _already_booked(existing: Booking, session_id: str) -> str:
    message = f"An interview is already booked with {existing.email} (Booking ID {existing.id})."
    if existing.session_id == session_id:
        return f"{message} To book again, say 'cancel booking {existing.id}' first."
    return message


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
