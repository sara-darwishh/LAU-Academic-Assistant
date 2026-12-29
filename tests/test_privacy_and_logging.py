import importlib
import json

import pytest

from conftest import api_error, fake_llm
from lau_assistant import config
from lau_assistant.pipeline import Assistant
from lau_assistant.privacy import hide_secrets, redact

REFUSAL = {"status": "insufficient", "verdict": "info", "claims": []}
QUESTION = "I am 202401234, sara@example.com, +961 70 000 000. Can I repeat?"
PERSONAL = ("202401234", "example.com", "000 000")


def ask(retriever, log, *replies):
    app = Assistant(retriever, fake_llm(*replies), fake_llm(), log_path=log)
    return app, app.answer(QUESTION)


def test_personal_details_do_not_reach_the_model(retriever):
    app, _ = ask(retriever, None, REFUSAL)
    sent = app.writer.client.requests[0]["messages"][1]["content"]
    assert "Can I repeat?" in sent and not any(p in sent for p in PERSONAL)


def test_by_default_the_log_has_no_question_text(retriever, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_QUESTIONS", False)
    log = tmp_path / "logs" / "log.jsonl"
    ask(retriever, log, REFUSAL)
    text = log.read_text(encoding="utf-8")
    assert "Can I repeat" not in text and "question" not in json.loads(text)
    assert json.loads(text)["status"] == "refused"


def test_question_text_can_be_turned_on_but_stays_redacted(retriever, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_QUESTIONS", True)
    log = tmp_path / "log.jsonl"
    ask(retriever, log, REFUSAL)
    text = log.read_text(encoding="utf-8")
    assert "Can I repeat?" in text and not any(p in text for p in PERSONAL)


def test_failures_are_logged_without_the_api_key(retriever, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "my-very-secret-key")
    log = tmp_path / "log.jsonl"
    _, result = ask(retriever, log, api_error(401, "bad key: my-very-secret-key"))
    row = json.loads(log.read_text(encoding="utf-8"))
    assert (row["status"], row["error_type"]) == ("error", "api")
    assert "secret-key" not in str(row) + result.error


def test_a_broken_log_does_not_lose_the_answer(retriever, tmp_path):
    (tmp_path / "file").write_text("x")
    _, result = ask(retriever, tmp_path / "file" / "log.jsonl", REFUSAL)
    assert result.status == "refused"


@pytest.mark.parametrize("text", ["key AIza" + "x" * 30, "sk-" + "a1" * 12, "Bearer abcdefgh12345"])
def test_things_that_look_like_keys_are_hidden(text):
    assert "[secret removed]" in hide_secrets(text)


@pytest.mark.parametrize("text", ["Can I repeat with a 2.75 GPA?", "the 2026-2027 catalog",
                                  "I took 21 credits in 3 terms"])
def test_ordinary_text_is_kept(text):
    assert redact(text) == text


def test_names_are_not_detected():
    """A known limit, written down as a test so nobody believes otherwise."""
    assert redact("I am Sara Darwish") == "I am Sara Darwish"


class FilterReached(Exception):
    """The message passed the length check and got to the privacy filter."""


@pytest.fixture(params=["lau_assistant.pipeline", "lau_assistant.agent", "experiments.langchain_agent"])
def ask_with_a_trap(request, retriever, monkeypatch):
    """Assistant, plain agent or LangChain agent, with a filter that only reports what it was given."""
    if request.param.startswith("experiments"):
        pytest.importorskip("langchain")
    module = importlib.import_module(request.param)
    app = Assistant(retriever, fake_llm(), fake_llm(), log_path=None)

    def trap(text):
        raise FilterReached(len(text))
    monkeypatch.setattr(module, "redact", trap)
    if request.param.endswith("pipeline"):
        return app.answer
    return (module.LangChainPlanner(app, model=object()) if "langchain" in request.param
            else module.Planner(app, fake_llm())).plan


@pytest.mark.parametrize("message,length", [
    ("a", 1), ("a" * 499, 499), ("a" * 500, 500), ("  " + "a" * 500 + "\n", 500), (" " * 100_000 + "a" * 500, 500)])
def test_a_message_up_to_the_limit_reaches_the_privacy_filter(ask_with_a_trap, message, length):
    with pytest.raises(FilterReached) as reached:
        ask_with_a_trap(message)
    assert reached.value.args == (length,)


@pytest.mark.parametrize("message,reason", [
    ("a" * 501, "under 500"), ("a " * 251, "under 500"), ("a" * 200_000, "under 500"), ("a." * 100_000, "under 500"),
    ("1" * 200_000, "under 500"), ("", "Please"), (" " * 200_000, "Please"), (None, "Please")])
def test_a_message_over_the_limit_never_reaches_the_slow_filter(ask_with_a_trap, message, reason):
    with pytest.raises(ValueError, match=reason):
        ask_with_a_trap(message)


def test_a_message_at_the_limit_is_still_cleaned_before_the_model_sees_it(retriever):
    question = "I am sara@example.com, 202401234. ".ljust(499, "a") + "?"
    app = Assistant(retriever, fake_llm(REFUSAL), fake_llm(), log_path=None)
    app.answer(question)
    sent = app.writer.client.requests[0]["messages"][1]["content"]
    assert len(question) == 500 and "[email removed]" in sent and "[number removed]" in sent
    assert "example.com" not in sent and "202401234" not in sent
