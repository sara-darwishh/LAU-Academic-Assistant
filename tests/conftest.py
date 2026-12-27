"""Fakes, so tests are fast, free and need no API key or model download."""
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from lau_assistant import config
from lau_assistant.llm import LLM
from lau_assistant.retrieval import Retriever, load_index


class FakeClient:
    """Stands in for Gemini. Replies in order; an Exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def fake_llm(*replies, **options):
    options.setdefault("sleep", lambda seconds: None)
    return LLM("fake-model", client=FakeClient(*replies), **options)


REQUEST = httpx.Request("POST", "http://test")


def api_error(code, message="x", headers=None):
    return APIStatusError(message, body=None,
                          response=httpx.Response(code, request=REQUEST, headers=headers))


def verified(*labels, addresses="yes", verdict="not_applicable"):
    """A verifier reply. Each label is (support, relevance)."""
    return {"claims": [{"id": n, "support": s, "relevance": r, "reason": "because"}
                       for n, (s, r) in enumerate(labels, start=1)],
            "answer": {"addresses_question": addresses, "verdict": verdict, "reason": "because"}}


GOOD = ("supported", "relevant")


@pytest.fixture
def chunks():
    return json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def retriever():
    """Every question 'looks like' rule 1, using the real saved vectors."""
    index = load_index()
    return Retriever(encode=lambda text: index[0]["embedding"], chunks=index)
