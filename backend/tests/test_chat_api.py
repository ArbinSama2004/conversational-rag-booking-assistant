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
from app.schemas.booking import BookingExtraction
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
    from app.schemas.booking import BookingDraft

    memory.save_draft(
        "s1",
        BookingDraft(name="A", email="a@example.com", date=dt.date(2020, 1, 1), time=dt.time(9)),
    )
    response = say(client, "yes")
    assert "already passed" in response.json()["answer"]
    assert bookings(engine) == []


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
