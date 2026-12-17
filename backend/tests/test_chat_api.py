import datetime as dt
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from redis import RedisError
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.infrastructure.redis import ChatMemory
from app.models.booking import Booking
from app.repositories.vector_store import VectorStore
from app.schemas.booking import BookingDraft, BookingExtraction
from app.services.booking import merge_extraction
from app.services.rag import RAGService
from tests.conftest import FakeLLM

FUTURE = dt.date.today() + dt.timedelta(days=30)


def say(client: TestClient, message: str, session_id: str = "s1") -> Response:
    return client.post("/api/v1/chat", json={"session_id": session_id, "message": message})


def bookings(engine: Engine) -> list[Booking]:
    with Session(engine) as session:
        return list(session.scalars(select(Booking)))


def start_complete_booking(client: TestClient, llm: FakeLLM) -> Response:
    llm.extractions.append(
        BookingExtraction(
            intent="booking",
            name="Asha",
            email="asha@example.com",
            date=FUTURE.isoformat(),
            time="14:30",
        )
    )
    return say(client, f"Book an interview for Asha, asha@example.com, {FUTURE} at 14:30")


# --- RAG ---


def test_answer_uses_retrieved_chunks(
    client: TestClient, llm: FakeLLM, vector_store: VectorStore
) -> None:
    vector_store.add("doc1", "policy.txt", ["Employees get 18 days of leave."])
    llm.replies.append("18 days.")

    response = say(client, "How much leave is there?")

    assert response.status_code == 200
    assert response.json()["answer"] == "18 days."
    assert response.json()["sources"][0]["filename"] == "policy.txt"
    assert "Employees get 18 days of leave." in llm.prompts[0]


def test_no_documents_does_not_call_the_llm(client: TestClient, llm: FakeLLM) -> None:
    response = say(client, "How much leave is there?")
    assert "upload" in response.json()["answer"]
    assert llm.prompts == []


def test_follow_up_is_rewritten_with_history(
    client: TestClient, llm: FakeLLM, vector_store: VectorStore
) -> None:
    vector_store.add("doc1", "policy.txt", ["Leave policy text."])
    llm.replies.append("18 days.")
    say(client, "How much annual leave is there?")

    llm.replies.extend(["Can annual leave be carried over?", "Yes, 5 days."])
    with patch.object(vector_store, "search", wraps=vector_store.search) as search:
        response = say(client, "Can I carry it over?")

    search.assert_called_once_with("Can annual leave be carried over?", 3)
    assert "How much annual leave is there?" in llm.prompts[1]
    assert response.json()["answer"] == "Yes, 5 days."


@pytest.mark.parametrize(
    "message",
    [
        "tell me about the document",
        "what is the document about",
        "what's this file about?",
        "Summarize the document",
        "give me an overview",
    ],
)
def test_document_overview_questions_skip_the_score_threshold(
    message: str, llm: FakeLLM, vector_store: VectorStore
) -> None:
    vector_store.add("doc1", "jobs.txt", ["Open roles: AI Engineer Trainee in Kathmandu."])
    llm.replies.append("It lists job openings.")
    rag = RAGService(llm, vector_store, top_k=3, min_score=0.99)  # type: ignore[arg-type]

    answer, sources = rag.answer(message, [])

    assert answer == "It lists job openings."
    assert sources[0].filename == "jobs.txt"


def test_specific_question_below_the_threshold_finds_nothing(
    llm: FakeLLM, vector_store: VectorStore
) -> None:
    vector_store.add("doc1", "jobs.txt", ["Open roles: AI Engineer Trainee in Kathmandu."])
    rag = RAGService(llm, vector_store, top_k=3, min_score=0.99)  # type: ignore[arg-type]

    answer, sources = rag.answer("What is the leave policy?", [])

    assert "couldn't find anything relevant" in answer
    assert sources == []
    assert llm.prompts == []


def test_sessions_do_not_share_history(client: TestClient, memory: ChatMemory) -> None:
    say(client, "hello", session_id="a")
    assert len(memory.get_history("a")) == 2
    assert memory.get_history("b") == []


def test_history_is_trimmed(memory: ChatMemory) -> None:
    for i in range(5):
        memory.add_turn("s1", f"q{i}", f"a{i}")
    assert [m.content for m in memory.get_history("s1")] == ["q3", "a3", "q4", "a4"]


# --- Booking ---


def test_nothing_is_saved_before_confirmation(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    response = start_complete_booking(client, llm)
    assert "Reply 'yes' to confirm" in response.json()["answer"]
    assert bookings(engine) == []


def test_confirmation_saves_booking_once(
    client: TestClient, llm: FakeLLM, engine: Engine, memory: ChatMemory
) -> None:
    start_complete_booking(client, llm)
    response = say(client, "yes")

    saved = bookings(engine)
    assert len(saved) == 1
    assert response.json()["booking_id"] == saved[0].id
    assert (saved[0].name, saved[0].email) == ("Asha", "asha@example.com")
    assert (saved[0].date, saved[0].time) == (FUTURE, dt.time(14, 30))
    assert memory.get_draft("s1") is None


def test_cancel_discards_draft(
    client: TestClient, llm: FakeLLM, engine: Engine, memory: ChatMemory
) -> None:
    start_complete_booking(client, llm)
    say(client, "cancel")
    assert memory.get_draft("s1") is None
    assert bookings(engine) == []


def test_fields_are_collected_across_turns(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(BookingExtraction(intent="booking"))
    first = say(client, "I want to book an interview")
    assert "name, email, date, time" in first.json()["answer"]

    llm.extractions.append(BookingExtraction(intent="booking", name="Asha"))
    second = say(client, "I'm Asha")
    assert "email, date, time" in second.json()["answer"]
    draft = memory.get_draft("s1")
    assert draft is not None and draft.name == "Asha"


def test_user_can_change_a_field(client: TestClient, llm: FakeLLM, memory: ChatMemory) -> None:
    start_complete_booking(client, llm)
    llm.extractions.append(BookingExtraction(intent="booking", time="16:00"))
    say(client, "make it 16:00")
    draft = memory.get_draft("s1")
    assert draft is not None and draft.time == dt.time(16) and draft.name == "Asha"


def test_question_during_booking_goes_to_rag(
    client: TestClient, llm: FakeLLM, vector_store: VectorStore, memory: ChatMemory
) -> None:
    start_complete_booking(client, llm)
    vector_store.add("doc1", "office.txt", ["The office is in Kathmandu."])
    llm.extractions.append(BookingExtraction(intent="question"))
    llm.replies.extend(["Where is the office?", "Kathmandu."])

    response = say(client, "Where is the office?")

    assert response.json()["answer"] == "Kathmandu."
    assert memory.get_draft("s1") is not None


def test_question_mentioning_interview_goes_to_rag(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(BookingExtraction(intent="question"))
    response = say(client, "How many interview rounds are there?")
    assert "upload" in response.json()["answer"]
    assert memory.get_draft("s1") is None


@pytest.mark.parametrize(
    ("message", "fields", "expected"),
    [
        ("my email is asha@nowhere", {"email": "asha@nowhere"}, "not a valid email"),
        ("on 2020-01-01", {"date": "2020-01-01"}, "in the past"),
        ("on the 45th", {"date": "2030-13-45"}, "couldn't understand the date"),
        ("at 99", {"time": "99:99"}, "couldn't understand the time"),
    ],
)
def test_invalid_values_are_rejected(
    client: TestClient,
    llm: FakeLLM,
    memory: ChatMemory,
    message: str,
    fields: dict[str, str],
    expected: str,
) -> None:
    llm.extractions.append(BookingExtraction(intent="booking", **fields))  # type: ignore[arg-type]
    response = say(client, f"book interview, {message}")

    assert expected in response.json()["answer"]
    draft = memory.get_draft("s1")
    assert draft is not None and len(draft.missing_fields()) == 4


def test_values_invented_by_the_llm_are_ignored(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(
        BookingExtraction(
            intent="booking",
            name="John Doe",
            email="john@example.com",
            date=FUTURE.isoformat(),
            time="10:00",
        )
    )
    say(client, "I would like to book an interview")
    draft = memory.get_draft("s1")
    assert draft is not None and len(draft.missing_fields()) == 4


def test_yes_on_incomplete_draft_does_not_save(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    llm.extractions.extend([BookingExtraction(intent="booking")] * 2)
    say(client, "book an interview")
    say(client, "yes")
    assert bookings(engine) == []


def test_time_already_passed_is_not_saved(
    client: TestClient, engine: Engine, memory: ChatMemory
) -> None:
    memory.save_draft(
        "s1",
        BookingDraft(name="A", email="a@example.com", date=dt.date(2020, 1, 1), time=dt.time(9)),
    )
    response = say(client, "yes")
    assert "already passed" in response.json()["answer"]
    assert bookings(engine) == []


# --- Intent and date/time regressions ---


@pytest.mark.parametrize(
    "message",
    [
        "I want to book an interview",
        "Can we schedule an interview",
        "Please arrange an interview for me",
        "I need an interview appointment",
        "I'd like to get my interview scheduled",
    ],
)
def test_interview_phrasings_start_a_booking(
    client: TestClient, llm: FakeLLM, memory: ChatMemory, message: str
) -> None:
    llm.extractions.append(BookingExtraction(intent="booking"))
    assert "please provide your" in say(client, message).json()["answer"]
    assert memory.get_draft("s1") is not None


@pytest.mark.parametrize(
    "message", ["Book a flight to London", "Can you book me a hotel", "Reserve a table for two"]
)
@pytest.mark.parametrize("active", [False, True])
def test_unsupported_requests_do_not_touch_booking(
    client: TestClient, llm: FakeLLM, memory: ChatMemory, message: str, active: bool
) -> None:
    if active:
        start_complete_booking(client, llm)
    before = memory.get_draft("s1")
    response = say(client, message)
    assert "I can only book interviews" in response.json()["answer"]
    assert memory.get_draft("s1") == before


@pytest.mark.parametrize(
    "message",
    [
        "What does the book say about Python?",
        "How many interview rounds are there?",
    ],
)
def test_non_interview_messages_go_to_rag(
    client: TestClient, llm: FakeLLM, memory: ChatMemory, message: str
) -> None:
    assert "upload" in say(client, message).json()["answer"]
    assert memory.get_draft("s1") is None


@pytest.mark.parametrize(
    "message", ["booking ID 3", "I have 2 questions", "the market", "I am satisfied"]
)
def test_unrelated_text_is_not_a_date_or_time(message: str) -> None:
    extraction = BookingExtraction(intent="booking", date=FUTURE.isoformat(), time="15:00")
    draft, errors = merge_extraction(BookingDraft(), extraction, message, dt.date.today())
    assert draft == BookingDraft()
    assert errors == []


@pytest.mark.parametrize(
    "message", ["2030-03-10", "10 March", "March 10th", "next Friday", "tomorrow"]
)
def test_llm_date_is_used_when_the_text_hints_at_a_date(message: str) -> None:
    """With read_text=False only the LLM's value counts, but the text must still hint at it."""
    extraction = BookingExtraction(intent="booking", date=FUTURE.isoformat())
    draft, _ = merge_extraction(
        BookingDraft(), extraction, message, dt.date.today(), read_text=False
    )
    assert draft.date == FUTURE


@pytest.mark.parametrize("message", ["15:00", "3pm", "3 p.m.", "at 3", "noon"])
def test_llm_time_is_used_when_the_text_hints_at_a_time(message: str) -> None:
    extraction = BookingExtraction(intent="booking", time="15:00")
    draft, _ = merge_extraction(
        BookingDraft(), extraction, message, dt.date.today(), read_text=False
    )
    assert draft.time == dt.time(15)


@pytest.mark.parametrize(
    ("message", "extraction"),
    [
        ("Tell me about the leave policy", BookingExtraction(intent="booking")),
        (
            "Is the office in Kathmandu open on Friday?",
            BookingExtraction(intent="question", name="Kathmandu", date=FUTURE.isoformat()),
        ),
    ],
)
def test_unrelated_message_during_booking_goes_to_rag_and_keeps_draft(
    client: TestClient,
    llm: FakeLLM,
    memory: ChatMemory,
    message: str,
    extraction: BookingExtraction,
) -> None:
    start_complete_booking(client, llm)
    before = memory.get_draft("s1")
    llm.extractions.append(extraction)
    llm.replies.append("rewritten query")  # history exists, so RAG rewrites first

    assert "upload" in say(client, message).json()["answer"]
    assert memory.get_draft("s1") == before


def test_invalid_value_during_booking_returns_error_and_keeps_draft(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    start_complete_booking(client, llm)
    before = memory.get_draft("s1")
    llm.extractions.append(BookingExtraction(intent="booking", date="2020-01-01"))
    assert "in the past" in say(client, "change it to 2020-01-01").json()["answer"]
    assert memory.get_draft("s1") == before


def test_repeating_a_saved_value_stays_in_booking(client: TestClient, llm: FakeLLM) -> None:
    start_complete_booking(client, llm)
    llm.extractions.append(BookingExtraction(intent="booking", time="14:30"))
    assert "Reply 'yes' to confirm" in say(client, "14:30").json()["answer"]


# --- Saved bookings ---


def book_and_confirm(client: TestClient, llm: FakeLLM) -> int:
    start_complete_booking(client, llm)
    booking_id = say(client, "yes").json()["booking_id"]
    assert isinstance(booking_id, int)
    return booking_id


@pytest.mark.parametrize(
    "template",
    [
        "when was my interview booked Booking ID: {id}.",
        "What are the details of booking {id}?",
        "show booking id {id}",
        "can you provide information on booking id {id}",
        "booking ID {id}",
    ],
)
def test_saved_booking_can_be_looked_up_by_id(
    client: TestClient, llm: FakeLLM, memory: ChatMemory, template: str
) -> None:
    booking_id = book_and_confirm(client, llm)
    response = say(client, template.format(id=booking_id)).json()
    assert f"Booking ID {booking_id}: Asha" in response["answer"]
    assert response["booking_id"] == booking_id
    assert memory.get_draft("s1") is None  # no new booking was started


def test_saved_booking_can_be_looked_up_without_id(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    booking_id = book_and_confirm(client, llm)
    answer = say(client, "when was my interview booked").json()["answer"]
    assert f"Booking ID {booking_id}: Asha" in answer
    assert memory.get_draft("s1") is None


def test_lookup_with_no_bookings(client: TestClient, memory: ChatMemory) -> None:
    assert "no booked interviews" in say(client, "What is my booking ID?").json()["answer"]
    assert memory.get_draft("s1") is None


def test_saved_booking_can_be_cancelled(
    client: TestClient, llm: FakeLLM, engine: Engine, memory: ChatMemory
) -> None:
    booking_id = book_and_confirm(client, llm)
    answer = say(client, f"cancel booking {booking_id}").json()["answer"]
    assert f"Booking {booking_id} is cancelled" in answer
    assert bookings(engine) == []
    assert memory.get_draft("s1") is None


def test_cancel_without_id_asks_which_booking(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    booking_id = book_and_confirm(client, llm)
    answer = say(client, "cancel my interview").json()["answer"]
    assert f"cancel booking {booking_id}" in answer
    assert len(bookings(engine)) == 1


def test_bookings_of_other_sessions_are_not_visible(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    booking_id = book_and_confirm(client, llm)
    other = say(client, f"show booking {booking_id}", session_id="other").json()["answer"]
    assert "couldn't find" in other
    say(client, f"cancel booking {booking_id}", session_id="other")
    assert len(bookings(engine)) == 1


def test_booking_lookup_during_draft_keeps_the_draft(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    start_complete_booking(client, llm)
    before = memory.get_draft("s1")
    assert "couldn't find booking 99" in say(client, "show booking 99").json()["answer"]
    assert memory.get_draft("s1") == before


# --- Small talk ---


@pytest.mark.parametrize("message", ["hello", "Hi!", "hello what can you help me with"])
def test_greeting_and_capability_questions_do_not_use_rag(
    client: TestClient, llm: FakeLLM, vector_store: VectorStore, message: str
) -> None:
    vector_store.add("doc1", "paper.pdf", ["Attention is all you need."])
    response = say(client, message).json()
    assert "book an interview" in response["answer"]
    assert response["sources"] == []
    assert llm.prompts == []


# --- Failures ---


@pytest.mark.parametrize(
    "payload", [{}, {"session_id": "s1"}, {"session_id": "s1", "message": "   "}]
)
def test_invalid_request_body(client: TestClient, payload: dict[str, str]) -> None:
    assert client.post("/api/v1/chat", json=payload).status_code == 422


def test_redis_down_returns_503(client: TestClient, memory: ChatMemory) -> None:
    with patch.object(memory, "_client") as redis:
        redis.get.side_effect = RedisError("down")
        assert say(client, "hello").status_code == 503


# --- Small-model regressions: the LLM mislabels intent or misses the name ---


def test_interview_request_labelled_question_by_the_llm_still_starts_a_booking(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(BookingExtraction(intent="question"))
    response = say(client, "I want to book an interview")
    assert "please provide your" in response.json()["answer"]
    assert memory.get_draft("s1") is not None


def test_real_question_about_booking_still_goes_to_rag(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(BookingExtraction(intent="question"))
    response = say(client, "How do I book an interview?")
    assert "upload" in response.json()["answer"]
    assert memory.get_draft("s1") is None


def test_full_flow_after_document_chat_with_name_missed_by_the_llm(
    client: TestClient,
    llm: FakeLLM,
    engine: Engine,
    vector_store: VectorStore,
) -> None:
    vector_store.add("doc1", "jobs.txt", ["Open roles: AI Engineer Trainee in Kathmandu."])
    llm.replies.append("Job openings.")
    say(client, "what jobs are available")

    llm.extractions.append(BookingExtraction(intent="question"))  # mislabelled
    assert "please provide your" in say(client, "I want to book an interview").json()["answer"]

    # The LLM returns the email, date and time but no name.
    llm.extractions.append(
        BookingExtraction(
            intent="booking",
            email="john@gmail.com",
            date=FUTURE.isoformat(),
            time="18:00",
        )
    )
    summary = say(client, f"John, john@gmail.com, {FUTURE:%d %b %Y}, 6pm").json()["answer"]
    assert "Name: John" in summary and "Reply 'yes' to confirm" in summary
    assert bookings(engine) == []

    confirmed = say(client, "yes").json()
    assert confirmed["booking_id"] is not None
    assert f"Booking ID: {confirmed['booking_id']}" in confirmed["answer"]

    cancelled = say(client, f"cancel booking id {confirmed['booking_id']}").json()["answer"]
    assert "cancelled" in cancelled
    assert bookings(engine) == []


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Arbin sama, sama@gmail.com, tomorrow, 3pm, for Senior Backend Engineer", "Arbin sama"),
        ("John, john@gmail.com, 20 dec 2026, 6pm", "John"),
        ("my name is Asha Rai, asha@example.com", "Asha Rai"),
        ("Asha Rai asha@example.com", None),
        ("yes, asha@example.com", None),
        ("book interview, my email is asha@nowhere", None),
        ("sama@gmail.com, tomorrow, 3pm", None),
        ("I am satisfied", None),
        ("20 dec 2026, john@gmail.com", None),
    ],
)
def test_name_is_found_without_the_llm(message: str, expected: str | None) -> None:
    from app.services.booking import guess_name

    assert guess_name(message) == expected


def test_partial_name_from_the_llm_is_completed() -> None:
    extraction = BookingExtraction(intent="booking", name="Arbin")
    draft, _ = merge_extraction(
        BookingDraft(), extraction, "Arbin sama, sama@gmail.com, 3pm", dt.date.today()
    )
    assert draft.name == "Arbin sama"


# --- Text parsing, duplicate emails and multi-booking lookup ---

TOMORROW = dt.date.today() + dt.timedelta(days=1)


def book(client: TestClient, llm: FakeLLM, name: str, email: str, session_id: str = "s1") -> dict:  # type: ignore[type-arg]
    """Book an interview with an LLM that finds nothing, so only the text parsing counts."""
    llm.extractions.append(BookingExtraction(intent="booking"))
    say(client, f"book interview {name}, {email}, tomorrow, 10pm", session_id)
    return say(client, "yes", session_id).json()  # type: ignore[no-any-return]


def test_weak_llm_still_gets_name_email_date_and_time_from_the_text(
    client: TestClient, llm: FakeLLM
) -> None:
    llm.extractions.append(BookingExtraction(intent="booking"))
    answer = say(client, "book interview Sama, sama@gmail.com, tomorrow, 10pm").json()["answer"]
    assert "Name: Sama" in answer
    assert "Email: sama@gmail.com" in answer
    assert f"{TOMORROW:%Y-%m-%d}" in answer
    assert "Time: 22:00" in answer


def test_the_llm_cannot_turn_10pm_into_18_00(client: TestClient, llm: FakeLLM) -> None:
    llm.extractions.append(BookingExtraction(intent="booking", time="18:00"))
    answer = say(client, "book interview Sama, sama@gmail.com, tomorrow, 10pm").json()["answer"]
    assert "Time: 22:00" in answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10pm", dt.time(22, 0)),
        ("10 pm", dt.time(22, 0)),
        ("10:30 p.m.", dt.time(22, 30)),
        ("12am", dt.time(0, 0)),
        ("12pm", dt.time(12, 0)),
        ("9:05am", dt.time(9, 5)),
        ("22:00", dt.time(22, 0)),
        ("at 14:30", dt.time(14, 30)),
        ("noon", dt.time(12, 0)),
        ("2027-02-10", None),
        ("booking id 3", None),
        ("at 99", None),
    ],
)
def test_parse_time(text: str, expected: dt.time | None) -> None:
    from app.services.booking import parse_time

    assert parse_time(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2027-02-10", dt.date(2027, 2, 10)),
        ("20 dec 2026", dt.date(2026, 12, 20)),
        ("20th December 2026", dt.date(2026, 12, 20)),
        ("dec 20, 2026", dt.date(2026, 12, 20)),
        ("tomorrow", dt.date(2026, 12, 18)),
        ("today", dt.date(2026, 12, 17)),
        ("day after tomorrow", dt.date(2026, 12, 19)),
        ("friday", dt.date(2026, 12, 18)),
        ("next thursday", dt.date(2026, 12, 24)),
        ("5 jan", dt.date(2027, 1, 5)),
        ("the market", None),
        ("I am satisfied", None),
    ],
)
def test_parse_date(text: str, expected: dt.date | None) -> None:
    from app.services.booking import parse_date

    assert parse_date(text, dt.date(2026, 12, 17)) == expected  # a Thursday


def test_impossible_date_gets_a_clear_error() -> None:
    extraction = BookingExtraction(intent="booking")
    draft, errors = merge_extraction(
        BookingDraft(), extraction, "31 feb 2027", dt.date(2026, 12, 17)
    )
    assert draft.date is None
    assert "couldn't understand the date" in errors[0]


def test_a_question_does_not_change_the_draft_from_its_text(
    client: TestClient, llm: FakeLLM, memory: ChatMemory
) -> None:
    llm.extractions.append(BookingExtraction(intent="booking"))
    say(client, "book interview Sama, sama@gmail.com, tomorrow, 10pm")
    llm.extractions.append(BookingExtraction(intent="question"))
    llm.replies.extend(["x", "y"])
    say(client, "see you friday at 9am")
    draft = memory.get_draft("s1")
    assert draft is not None and draft.date == TOMORROW and draft.time == dt.time(22, 0)


# duplicate email


def test_same_email_cannot_book_twice(client: TestClient, llm: FakeLLM, engine: Engine) -> None:
    first = book(client, llm, "Arbin", "arbin@gmail.com")
    assert first["booking_id"] == 1

    llm.extractions.append(BookingExtraction(intent="booking"))
    answer = say(client, "book interview Arbin, ARBIN@gmail.com, tomorrow, 10pm").json()["answer"]

    assert "already booked" in answer
    assert "Booking ID 1" in answer
    assert "cancel booking 1" in answer
    assert len(bookings(engine)) == 1


def test_duplicate_email_from_another_session_is_blocked_without_a_cancel_hint(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    book(client, llm, "Arbin", "arbin@gmail.com", session_id="a")
    llm.extractions.append(BookingExtraction(intent="booking"))
    answer = say(client, "book interview Arbin, arbin@gmail.com, tomorrow, 10pm", "b").json()[
        "answer"
    ]
    assert "already booked" in answer and "Booking ID 1" in answer
    assert "cancel booking" not in answer
    assert len(bookings(engine)) == 1


def test_email_can_be_reused_after_the_booking_is_cancelled(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    book(client, llm, "Arbin", "arbin@gmail.com")
    say(client, "cancel booking id 1")
    assert book(client, llm, "Arbin", "arbin@gmail.com")["booking_id"] is not None
    assert len(bookings(engine)) == 1


def test_duplicate_is_also_caught_at_confirmation(
    client: TestClient, llm: FakeLLM, engine: Engine
) -> None:
    """Two sessions start with the same email before either has confirmed."""
    llm.extractions.extend([BookingExtraction(intent="booking")] * 2)
    say(client, "book interview Arbin, arbin@gmail.com, tomorrow, 10pm", "a")
    say(client, "book interview Arbin, arbin@gmail.com, tomorrow, 10pm", "b")
    assert say(client, "yes", "a").json()["booking_id"] == 1
    answer = say(client, "yes", "b").json()["answer"]
    assert "already booked" in answer and "Booking ID 1" in answer
    assert len(bookings(engine)) == 1


# several bookings at once


def make_three(client: TestClient, llm: FakeLLM) -> None:
    for name in ("Arbin", "Sama", "Binod"):
        book(client, llm, name, f"{name.lower()}@gmail.com")


def test_several_booking_ids_in_one_message(client: TestClient, llm: FakeLLM) -> None:
    make_three(client, llm)
    answer = say(client, "provide information on booking id 1 2 and 3").json()["answer"]
    assert [f"Booking ID {i}" in answer for i in (1, 2, 3)] == [True, True, True]
    assert "Arbin" in answer and "Sama" in answer and "Binod" in answer


@pytest.mark.parametrize(
    "message",
    [
        "tell me about all the bookings",
        "show my bookings",
        "list all bookings",
        "what are all my interviews",
        "Can you show all the booked interviews?",
    ],
)
def test_list_all_bookings(client: TestClient, llm: FakeLLM, message: str) -> None:
    make_three(client, llm)
    answer = say(client, message).json()["answer"]
    assert [f"Booking ID {i}" in answer for i in (1, 2, 3)] == [True, True, True]


def test_listing_with_no_bookings(client: TestClient) -> None:
    answer = say(client, "tell me about all the bookings").json()["answer"]
    assert "no booked interviews" in answer


def test_missing_ids_are_reported_next_to_found_ones(client: TestClient, llm: FakeLLM) -> None:
    make_three(client, llm)
    answer = say(client, "show booking id 2 and 9").json()["answer"]
    assert "Booking ID 2" in answer and "couldn't find booking 9" in answer


def test_cancel_several_bookings(client: TestClient, llm: FakeLLM, engine: Engine) -> None:
    make_three(client, llm)
    answer = say(client, "cancel booking id 1 and 3").json()["answer"]
    assert "Booking 1 is cancelled" in answer and "Booking 3 is cancelled" in answer
    assert [b.id for b in bookings(engine)] == [2]


def test_one_id_still_returns_its_booking_id(client: TestClient, llm: FakeLLM) -> None:
    make_three(client, llm)
    assert say(client, "show booking id 2").json()["booking_id"] == 2


@pytest.mark.parametrize(
    "message",
    [
        "What are all the interview rounds?",
        "what does the document say about bookings?",
        "What interviews does the company run?",
    ],
)
def test_document_questions_are_not_mistaken_for_booking_lookups(
    client: TestClient, message: str
) -> None:
    assert "upload" in say(client, message).json()["answer"]
