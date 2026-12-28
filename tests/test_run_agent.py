"""The evaluation command itself, from start to finish, with fake replies instead of Gemini.

The real OpenAI, LangChain and Google libraries run here. Only the network is replaced.
"""
import importlib
import json
from pathlib import Path

import httpx
import pytest

from evals import compare, run_agent
from evals.request_meter import RequestMeter, RunStopped, tokens_in
from lau_assistant import config, pipeline
from lau_assistant.retrieval import Retriever, load_index

URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CASES = json.loads((Path(run_agent.__file__).parent / "datasets" / "agent_cases.json").read_text(encoding="utf-8"))
DONE = {"google": {"candidates": [{"content": {"role": "model", "parts": [{"text": "done"}]}, "finishReason": "STOP"}],
                   "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5,
                                     "thoughtsTokenCount": 15, "totalTokenCount": 120}},
        "openai": {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                   "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}}


@pytest.fixture
def gemini(monkeypatch, tmp_path):
    """Set .status to change the replies. .sent counts what reaches the network."""
    class Fake:
        status, sent, looks_up_rules = 200, 0, False
    fake = Fake()
    for name in ("httpx", "httpx2"):
        try:
            library = importlib.import_module(name)
        except ImportError:
            continue

        def reply(transport, request, library=library):
            fake.sent += 1
            kind = "openai" if "/openai/" in request.url.path else "google"
            body = DONE[kind] if fake.status == 200 else {"error": {"code": fake.status, "message": "busy", "status": "X"}}
            if fake.looks_up_rules and kind == "google" and b"functionResponse" not in request.read():
                call = {"functionCall": {"name": "look_up_rules", "args": {"question": "Can I repeat it?"}}}
                body = {**body, "candidates": [{"content": {"role": "model", "parts": [call]}, "finishReason": "STOP"}]}
            return library.Response(fake.status, json=body, request=request)
        monkeypatch.setattr(library.HTTPTransport, "handle_request", reply)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr("lau_assistant.llm.wait_seconds", lambda attempt: 0)
    for name, value in (("LLM_BASE_URL", URL), ("LLM_API_KEY", "SECRET-KEY"), ("LLM_MODEL", "gemini-test"),
                        ("VERIFIER_MODEL", "gemini-test"), ("LLM_RPM", 0)):
        monkeypatch.setattr(config, name, value)
    index = load_index()
    monkeypatch.setattr(pipeline, "Retriever", lambda: Retriever(encode=lambda t: index[0]["embedding"], chunks=index))
    monkeypatch.setattr(run_agent, "RESULTS", tmp_path)
    return fake


def saved(folder):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("agent_*.json"))]


@pytest.fixture(params=["plain", "langchain"])
def agent(request):
    if request.param == "langchain":
        pytest.importorskip("langchain_google_genai")
    return request.param


def test_real_requests_and_tokens_are_recorded(agent, gemini, tmp_path, capsys):
    run_agent.main(["--agent", agent])
    report, = saved(tmp_path)
    assert [r["case"]["id"] for r in report["rows"]] == [c["id"] for c in CASES] and len(CASES) == 12
    use = report["usage"]
    assert use["requests"] == gemini.sent == 12
    assert (use["input_tokens"], use["output_tokens"], use["total_tokens"]) == (1200, 240, 1440)
    assert "Really sent: 12 requests" in capsys.readouterr().out
    assert "SECRET-KEY" not in json.dumps(report)


def test_one_request_is_tried_three_times_at_most(agent, gemini, tmp_path, capsys):
    gemini.status = 503
    run_agent.main(["--agent", agent])
    report, = saved(tmp_path)
    assert gemini.sent == report["usage"]["requests"] == report["usage"]["failed_requests"] == 3 * 12
    assert {r["status"] for r in report["rows"]} == {"error"} and all(r["error"] for r in report["rows"])
    assert "Evaluated 0 of 12" in capsys.readouterr().out


def test_nothing_is_sent_after_the_limit_and_the_report_is_kept(agent, gemini, tmp_path):
    run_agent.main(["--agent", agent, "--max-requests", "5"])
    report, = saved(tmp_path)
    assert gemini.sent == 5 and report["usage"]["requests"] == 5
    assert len(report["rows"]) == 12
    assert [("limit of 5" in r["error"]) for r in report["rows"]] == [False] * 5 + [True] * 7
    path = next(tmp_path.glob("agent_*.json"))
    assert len(compare.load(path)["rows"]) == 12


@pytest.mark.parametrize("limit", [1, 2, 3, 60])
def test_requests_of_the_rag_pipeline_count_too(gemini, tmp_path, limit):
    """LangChain calls the pipeline as a tool. The limit must also work in there."""
    pytest.importorskip("langchain_google_genai")
    gemini.looks_up_rules = True
    run_agent.main(["--agent", "langchain", "--max-requests", str(limit)])
    report, = saved(tmp_path)
    kinds = {e["call"] for e in report["usage"]["log"]}
    assert gemini.sent == report["usage"]["requests"] <= limit and len(report["rows"]) == 12
    assert kinds == ({"gemini-test:generateContent"} | ({"completions"} if limit > 1 else set()))
    assert limit == 60 or gemini.sent == limit


def test_the_limit_also_stops_retries(agent, gemini, tmp_path):
    gemini.status = 429
    run_agent.main(["--agent", agent, "--max-requests", "4"])
    assert gemini.sent == 4


def test_only_the_agent_messages_are_opened(agent, gemini, monkeypatch):
    opened, read = [], Path.read_text

    def spy(path, *args, **options):
        opened.append(path.name)
        return read(path, *args, **options)
    monkeypatch.setattr(Path, "read_text", spy)
    run_agent.main(["--agent", agent])
    datasets = {p.name for p in (Path(run_agent.__file__).parent / "datasets").iterdir()} - {"fingerprints.json"}
    assert datasets & set(opened) == {"agent_cases.json"}


def test_an_existing_report_is_never_replaced(gemini, tmp_path, monkeypatch):
    class Frozen:
        @staticmethod
        def now():
            return __import__("datetime").datetime(2026, 1, 1)
    monkeypatch.setattr(run_agent, "datetime", Frozen)
    old = tmp_path / "agent_plain_20260101-000000.json"
    old.write_text("earlier result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_agent.main([])
    assert old.read_text(encoding="utf-8") == "earlier result"


def test_uncounted_requests_stop_the_run():
    class Hidden:
        def plan(self, message):
            return run_agent_plan(calls=1)

    def run_agent_plan(calls):
        from lau_assistant.agent import Plan
        return Plan("planned", calls=calls)
    rows = run_agent.evaluate(Hidden(), CASES, RequestMeter(URL, 5))
    assert len(rows) == 12 and all("without being counted" in r["error"] for r in rows)


def test_other_hosts_are_not_counted_and_the_library_is_restored(monkeypatch):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda self, request: httpx.Response(200, json={}, request=request))
    before = httpx.Client.send
    with RequestMeter(URL, 1) as meter:
        httpx.get("https://huggingface.co/x")
        httpx.get("https://generativelanguage.googleapis.com/a/b?key=SECRET-KEY")
        with pytest.raises(RunStopped):
            httpx.get("https://generativelanguage.googleapis.com/a/b")
    assert httpx.Client.send is before and meter.report()["requests"] == 1
    assert "SECRET-KEY" not in json.dumps(meter.report())


def test_token_formats():
    assert tokens_in(DONE["google"]) == tokens_in(DONE["openai"]) == (100, 20)
    assert tokens_in([]) == tokens_in({}) == (0, 0)
