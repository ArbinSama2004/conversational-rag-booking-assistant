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
        "booking ID 3",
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
def test_real_dates_are_recognized(message: str) -> None:
    extraction = BookingExtraction(intent="booking", date=FUTURE.isoformat())
    draft, _ = merge_extraction(BookingDraft(), extraction, message, dt.date.today())
    assert draft.date == FUTURE


@pytest.mark.parametrize("message", ["15:00", "3pm", "3 p.m.", "at 3", "noon"])
def test_real_times_are_recognized(message: str) -> None:
    extraction = BookingExtraction(intent="booking", time="15:00")
    draft, _ = merge_extraction(BookingDraft(), extraction, message, dt.date.today())
    assert draft.time == dt.time(15)


@pytest.mark.parametrize(
    ("message", "extraction"),
    [
        ("Tell me about the leave policy", BookingExtraction(intent="booking")),
        ("booking ID 3", BookingExtraction(intent="booking", date=FUTURE.isoformat())),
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
