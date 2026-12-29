import pytest
from fastapi.testclient import TestClient

from api import app, get_assistant
from conftest import GOOD, fake_llm, verified
from lau_assistant.pipeline import Assistant

REFUSAL = {"status": "insufficient", "verdict": "info", "claims": []}
WF = {"text": "A WF counts as a repeat.", "evidence_id": "chunk_1", "quote": "A WF in a course counts as a repeat."}
ANSWER = {"status": "answered", "verdict": "yes", "claims": [WF]}
NUMBERS = {"gpa": 2.4, "credits": 45, "course_credits": 3, "old_grade": "D"}


@pytest.fixture(autouse=True)
def clean():
    yield
    app.dependency_overrides.clear()


def client(retriever, *replies, verifier=()):
    fake = Assistant(retriever, fake_llm(*replies), fake_llm(*verifier), log_path=None,
                     second_chance=False)  # tested separately in test_correction.py
    app.dependency_overrides[get_assistant] = lambda: fake
    return TestClient(app)


def test_page_and_health(retriever):
    web = client(retriever)
    assert '<div id="root">' in web.get("/").text
    assert web.get("/health").json() == {"status": "ok"}


def test_answer_with_the_rule_text(retriever, chunks):
    reply = client(retriever, ANSWER, verifier=[verified(GOOD, verdict="correct")]).post(
        "/ask", json={"question": "Does a WF count?"}).json()
    assert (reply["status"], reply["claims"]) == ("answered", [WF])
    assert reply["sources"][0]["text"] == chunks[0]["text"]


def test_blocked_draft_is_not_sent_to_the_browser(retriever):
    lie = {**ANSWER, "claims": [{**WF, "text": "You need a 3.0 GPA."}]}
    reply = client(retriever, lie).post("/ask", json={"question": "Scholarship?"})
    assert reply.json()["status"] == "blocked" and reply.json()["failed_checks"] == ["facts"]
    assert "3.0" not in reply.text


def test_empty_question(retriever):
    assert client(retriever).post("/ask", json={"question": " "}).status_code == 422


@pytest.mark.parametrize("route", ["/ask", "/plan"])
@pytest.mark.parametrize("length", [501, 200_000])
def test_a_long_message_is_refused_with_a_clear_reason(retriever, route, length):
    from api import get_planner
    from lau_assistant.agent import Planner
    web = client(retriever)
    app.dependency_overrides[get_planner] = lambda: Planner(Assistant(retriever, fake_llm(), fake_llm(), log_path=None), fake_llm())
    reply = web.post(route, json={"question": "a" * length})
    assert reply.status_code == 422 and "500 characters" in reply.json()["detail"]


def test_failure_hides_technical_details(retriever):
    reply = client(retriever, "bad", "bad").post("/ask", json={"question": "Hello?"})
    assert reply.status_code == 503 and "ModelOutputError" not in reply.text


def test_plan_route(retriever, monkeypatch):
    from api import get_planner
    from test_agent import MESSAGE, VALUES, planner
    app.dependency_overrides[get_planner] = lambda: planner(retriever, [("calculate_repeat", VALUES)])
    reply = TestClient(app).post("/plan", json={"question": MESSAGE}).json()
    assert reply["status"] == "planned" and len(reply["calculations"][0]["outcomes"]) == 11
    assert reply["steps"] == [{"tool": "calculate_repeat", "ok": True, "seconds": reply["steps"][0]["seconds"]}]


def test_rules_can_be_browsed_without_a_key(chunks):
    rules = TestClient(app).get("/rules").json()
    assert [r["chunk_id"] for r in rules] == [c["chunk_id"] for c in chunks]
    assert rules[0]["text"] == chunks[0]["text"] and "embedding" not in rules[0]
    assert all(r["url"].startswith("https://") and r["topic"] for r in rules)


def test_the_page_gets_the_verdict_and_what_is_missing(retriever):
    unclear = {"status": "unclear", "verdict": "info", "claims": [], "about": "where"}
    web = client(retriever, ANSWER, unclear, verifier=[verified(GOOD, verdict="correct")])
    assert web.post("/ask", json={"question": "Does a WF count?"}).json()["verdict"] == "yes"
    reply = web.post("/ask", json={"question": "Elsewhere?"}).json()
    assert (reply["status"], reply["about"], reply["verdict"]) == ("clarify", "where", "")


def test_simulator_needs_no_assistant():
    reply = TestClient(app).post("/simulate", json=NUMBERS)
    assert reply.status_code == 200 and reply.json()["outcomes"][0] == {"grade": "A", "gpa": 2.6, "change": 0.2}
    assert TestClient(app).post("/simulate", json={**NUMBERS, "gpa": 9}).status_code == 422


def test_missing_setup_gives_a_clear_message(monkeypatch):
    def broken():
        raise RuntimeError("Missing LLM settings.")

    monkeypatch.setattr("api.load_assistant", broken)
    reply = TestClient(app).post("/ask", json={"question": "Hello?"})
    assert reply.status_code == 503 and "not set up yet" in reply.json()["detail"]


def test_the_search_model_is_loaded_before_the_first_question(monkeypatch, capsys):
    from types import SimpleNamespace
    loaded = []
    monkeypatch.setattr("api.load_assistant", lambda: SimpleNamespace(retriever=SimpleNamespace(encode=loaded.append)))
    with TestClient(app) as web:  # "with" runs the start of the server
        assert len(loaded) == 1
        assert web.get("/health").status_code == 200
    assert "Ready after" in capsys.readouterr().out and len(loaded) == 1


@pytest.mark.parametrize("error", [RuntimeError("bad key secret-key-123"), OSError("no internet")])
def test_the_page_works_when_loading_fails(error, monkeypatch, capsys):
    def broken():
        raise error

    monkeypatch.setattr("api.load_assistant", broken)
    with TestClient(app) as web:
        assert web.get("/health").status_code == 200
        assert web.post("/simulate", json=NUMBERS).status_code == 200
    shown = capsys.readouterr().out
    assert "not ready" in shown and "secret-key-123" not in shown
