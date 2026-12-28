"""Run both agents without a model: free, no key, no internet.

A script decides which tools are called, instead of Gemini. So this can test the loop around
the model: the same limits, the same safety checks, the same final plan. It can never show how
well a model chooses tools. Those results come only from evals/run_agent.py.
"""
import json
from types import SimpleNamespace

from lau_assistant.agent import Planner
from lau_assistant.llm import RateLimiter, Usage
from lau_assistant.pipeline import Result

EXAMPLE = "Example text for an offline test. Not an answer about LAU rules."


class ExampleAssistant:
    """Stands in for the RAG assistant, which stays as it is and is not called here."""

    def __init__(self):
        self.writer = SimpleNamespace(limiter=RateLimiter(0))

    def answer(self, question, topics=None):
        return Result("answered", EXAMPLE)


class ScriptedLLM:
    """For the plain agent. turns: one list of (tool, arguments) for each reply."""

    model = "scripted"

    def __init__(self, turns):
        self.turns, self.usage = list(turns), Usage()

    def choose_tools(self, messages, tools):
        self.usage.calls += 1
        turn = self.turns.pop(0) if self.turns else []
        return {"role": "assistant", "content": "" if turn else "done", "tool_calls": [
            {"id": f"call_{self.usage.calls}_{n}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(arguments)}}
            for n, (name, arguments) in enumerate(turn)]}


def scripted_chat_model(turns):
    """The same script for LangChain."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class ScriptedChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, **options):
            return self

    def replies():
        for number, turn in enumerate(turns):
            yield AIMessage(content="" if turn else "done", tool_calls=[
                {"name": name, "args": arguments, "id": f"call_{number}_{n}"}
                for n, (name, arguments) in enumerate(turn)])
        while True:
            yield AIMessage(content="done")

    return ScriptedChatModel(messages=replies())


def run_both(message, turns, assistant=None):
    """The same message and the same tool choices, through both loops."""
    from experiments.langchain_agent import LangChainPlanner
    assistant = assistant or ExampleAssistant()
    return {"plain": Planner(assistant, ScriptedLLM(turns)).plan(message),
            "langchain": LangChainPlanner(assistant, scripted_chat_model(turns)).plan(message)}


def outcome(plan):
    """What the student would get, without timings."""
    return {"status": plan.status, "message": plan.message, "calls": plan.calls,
            "calculations": [c["text"] for c in plan.calculations],
            "rules": [r["question"] for r in plan.rules],
            "steps": [(s["tool"], s["arguments"], s["ok"], s["note"]) for s in plan.steps]}
