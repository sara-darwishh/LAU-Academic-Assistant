"""Runs only where LangChain is installed (Python 3.10+). No API calls."""
import importlib
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from conftest import fake_llm  # noqa: E402
from experiments import langchain_agent, offline  # noqa: E402
from experiments.langchain_agent import LangChainPlanner, SharedLimiter  # noqa: E402
from lau_assistant import config  # noqa: E402
from lau_assistant.agent import MAX_STEPS  # noqa: E402
from lau_assistant.pipeline import Assistant  # noqa: E402
from test_agent import MESSAGE, VALUES  # noqa: E402


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **options):
        return self


def plan(retriever, *turns):
    messages = [AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"{i}{j}"}
                                                  for j, (n, a) in enumerate(turn)])
                for i, turn in enumerate(turns)] + [AIMessage(content="My GPA claim: 4.0!")] * 20
    assistant = Assistant(retriever, fake_llm(), fake_llm(), log_path=None)
    return LangChainPlanner(assistant, FakeModel(messages=iter(messages))).plan(MESSAGE)


def test_same_result_as_the_plain_agent(retriever):
    result = plan(retriever, [("calculate_repeat", {**VALUES, "new_grade": "B"})])
    assert result.status == "planned" and "about 2.53" in result.calculations[0]["text"]
    assert "4.0!" not in str(result)


def test_same_safety_rules(retriever):
    result = plan(retriever, [("calculate_repeat", {**VALUES, "gpa": 3.9})])
    assert not result.calculations and "did not give" in result.steps[0]["note"]


RULE = ("look_up_rules", {"question": "Can I repeat it?"})
B = ("calculate_repeat", {**VALUES, "new_grade": "B"})
ASK = ("ask_student", {"missing": ["gpa"]})


@pytest.mark.parametrize("turns", [
    [], [[B]], [[RULE, B]], [[RULE], [B]], [[ASK]], [[ASK], [B]],
    [[("calculate_repeat", {**VALUES, "gpa": 3.9})], [ASK]],            # an invented GPA
    [[("look_up_rules", {"question": f"Question {n}?"})] for n in range(30)],  # never says done
    [[("look_up_rules", {"question": f"Question {n}?"}) for n in range(9)]],   # too many at once
    [[B], [B]],                                                          # the same call twice
], ids=["nothing", "one", "two at once", "two turns", "ask", "ask then calculate", "invented", "endless",
        "too many", "repeated"])
def test_both_loops_do_the_same_with_the_same_choices(turns):
    plans = offline.run_both(MESSAGE, turns)
    assert offline.outcome(plans["plain"]) == offline.outcome(plans["langchain"])


def test_the_loop_always_ends():
    endless = [[("look_up_rules", {"question": f"Question {n}?"})] for n in range(30)]
    result = offline.run_both(MESSAGE, endless)["langchain"]
    assert len(result.steps) == result.calls == MAX_STEPS


def test_tools_never_run_at_the_same_time():
    class Slow(offline.ExampleAssistant):
        running = most = 0

        def answer(self, question, topics=None):
            self.running += 1
            self.most = max(self.most, self.running)
            time.sleep(0.02)
            self.running -= 1
            return super().answer(question)
    slow, questions = Slow(), [f"Question {n}?" for n in range(4)]
    turns = [[("look_up_rules", {"question": q}) for q in questions]]
    result = LangChainPlanner(slow, offline.scripted_chat_model(turns)).plan(MESSAGE)
    assert slow.most == 1 and [r["question"] for r in result.rules] == questions


@pytest.mark.parametrize("message", ["", "   ", None, "x" * 501])
def test_the_same_messages_are_refused_before_any_request(message):
    model = offline.scripted_chat_model([[B]])
    with pytest.raises(ValueError):
        LangChainPlanner(offline.ExampleAssistant(), model).plan(message)


def test_requests_are_counted_and_wait_for_the_shared_limit():
    waits = []
    model = offline.scripted_chat_model([[B]])
    model.rate_limiter = SharedLimiter(SimpleNamespace(wait=lambda: waits.append(1)))
    assert LangChainPlanner(offline.ExampleAssistant(), model).plan(MESSAGE).calls == len(waits) == 2


def test_an_api_error_is_reported_without_the_key(monkeypatch):
    class Broken(FakeModel):
        def _generate(self, *args, **options):
            raise RuntimeError("quota used up for key SECRET-KEY-123")
    monkeypatch.setattr(config, "LLM_API_KEY", "SECRET-KEY-123")
    result = LangChainPlanner(offline.ExampleAssistant(), Broken(messages=iter([]))).plan(MESSAGE)
    assert result.status == "error" and result.calls == 1
    assert "quota" in result.error and "SECRET" not in result.error


@pytest.mark.parametrize("url,expected", [
    ("https://generativelanguage.googleapis.com/v1beta/openai/", "ChatGoogleGenerativeAI"),
    ("http://localhost:11434/v1", "ChatOpenAI"),
])
def test_gemini_uses_the_google_connector(monkeypatch, url, expected):
    for name, value in (("LLM_BASE_URL", url), ("LLM_API_KEY", "test"), ("LLM_MODEL", "gemini-test")):
        monkeypatch.setattr(langchain_agent.config, name, value)
    model = langchain_agent.make_model(limiter="ours")
    assert type(model).__name__ == expected and model.rate_limiter.limiter == "ours"


@pytest.fixture(params=["https://generativelanguage.googleapis.com/v1beta/openai/", "http://localhost:11434/v1"],
                ids=["google connector", "openai connector"])
def network(request, monkeypatch):
    """The real connectors, with a network that fails. outcomes: a status code or "lost" for each attempt."""
    fake = SimpleNamespace(attempts=0, outcomes=[])
    good = {"candidates": [{"content": {"role": "model", "parts": [{"text": "done"}]}, "finishReason": "STOP"}],
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]}
    for name in ("httpx", "httpx2"):
        try:
            library = importlib.import_module(name)
        except ImportError:
            continue

        def reply(transport, sent, library=library):
            outcome = fake.outcomes[min(fake.attempts, len(fake.outcomes) - 1)]
            fake.attempts += 1
            if outcome == "lost":
                raise library.ConnectError("connection lost", request=sent)
            body = good if outcome == 200 else {"error": {"code": outcome, "message": "busy", "status": "X"}}
            return library.Response(outcome, json=body, request=sent)
        monkeypatch.setattr(library.HTTPTransport, "handle_request", reply)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    for name, value in (("LLM_BASE_URL", request.param), ("LLM_API_KEY", "test"), ("LLM_MODEL", "test")):
        monkeypatch.setattr(config, name, value)
    return fake


@pytest.mark.parametrize("problem", [503, 429, "lost"])
def test_three_attempts_in_total_with_both_connectors(network, problem):
    network.outcomes = [problem]
    with pytest.raises(Exception):
        langchain_agent.make_model().invoke("hello")
    assert network.attempts == langchain_agent.MAX_TRIES == 3


def test_the_third_attempt_can_still_succeed(network):
    network.outcomes = [503, 503, 200]
    assert langchain_agent.make_model().invoke("hello").text == "done"
    assert network.attempts == 3


def test_an_error_that_cannot_be_repaired_is_not_repeated(network):
    network.outcomes = [400]
    with pytest.raises(Exception):
        langchain_agent.make_model().invoke("hello")
    assert network.attempts == 1


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_the_limit_comes_from_one_setting(network, monkeypatch, limit):
    monkeypatch.setattr(langchain_agent, "MAX_TRIES", limit)
    network.outcomes = [503]
    with pytest.raises(Exception):
        langchain_agent.make_model().invoke("hello")
    assert network.attempts == limit
