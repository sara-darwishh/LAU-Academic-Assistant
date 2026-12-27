"""Runs only where LangChain is installed (Python 3.10+). No API calls."""
import pytest

pytest.importorskip("langchain")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from conftest import fake_llm  # noqa: E402
from experiments.langchain_agent import LangChainPlanner  # noqa: E402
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


def test_the_loop_always_ends(retriever):
    result = plan(retriever, *[[("ask_student", {"missing": ["gpa"]})]] * 30)
    assert result.status == "error"


@pytest.mark.parametrize("url,expected", [
    ("https://generativelanguage.googleapis.com/v1beta/openai/", "ChatGoogleGenerativeAI"),
    ("http://localhost:11434/v1", "ChatOpenAI"),
])
def test_gemini_uses_the_google_connector(monkeypatch, url, expected):
    from experiments import langchain_agent
    for name, value in (("LLM_BASE_URL", url), ("LLM_API_KEY", "test"), ("LLM_MODEL", "gemini-test")):
        monkeypatch.setattr(langchain_agent.config, name, value)
    assert type(langchain_agent.make_model()).__name__ == expected
