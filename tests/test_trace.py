"""The trace must be right, must not change an answer, and must not contain anybody's words."""
import json
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date

import pytest

from conftest import GOOD, api_error, fake_llm, verified
from evals.trace_report import main, read_log, report
from lau_assistant import config, pipeline
from lau_assistant.pipeline import Assistant
from lau_assistant.retrieval import Retriever, load_index
from lau_assistant.trace import COUNTED, Trace

QUESTION = "Can I ask to change my major whenever I want?"
OK = verified(GOOD, verdict="correct")
PARTLY = verified(("partial", "relevant"), addresses="partly", verdict="correct")
REFUSAL = {"status": "insufficient", "verdict": "info", "claims": []}
STEPS = ["search", "write", "check"]


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def answered(text, quote):
    rule = next(c for c in load_index() if c["metadata"]["rule_id"] == "B.1")
    return {"status": "answered", "verdict": "yes", "claims": [
        {"text": text, "evidence_id": rule["chunk_id"], "quote": quote}]}


SHORT = answered("You can ask for a change of major at any time.",
                 "ask the school concerned for a change of major at any time")
FULL = answered("You can ask at any time, but asking does not guarantee acceptance.",
                "Asking does not guarantee acceptance.")
UNQUOTED = answered("You can ask at any time.", "these words are not in the rule")

# name: (replies of the writer, replies of the checker, expected status, expected (step, attempt, ok))
CASES = {
    "answered": ([FULL], [OK], "answered", [(s, 1, True) for s in STEPS]),
    "refused": ([REFUSAL], [], "refused", [("search", 1, True), ("write", 1, True)]),
    "corrected": ([SHORT, FULL], [PARTLY, OK], "answered",
                  [(s, 1, True) for s in STEPS] + [(s, 2, True) for s in STEPS[1:]]),
    "still blocked by code": ([UNQUOTED, UNQUOTED], [], "blocked",
                              [(s, 1, True) for s in STEPS] + [(s, 2, True) for s in STEPS[1:]]),
    "writer fails": ([api_error(401, "bad key secret-key-123")], [], "error",
                     [("search", 1, True), ("write", 1, False)]),
    "checker fails": ([FULL], [api_error(401)], "error",
                      [("search", 1, True), ("write", 1, True), ("check", 1, False)]),
    "correction fails": ([SHORT, api_error(401)], [PARTLY], "error",
                         [(s, 1, True) for s in STEPS] + [("write", 2, False)]),
}


def ask(case, log):
    writer, verifier, *_ = CASES[case]
    index = load_index()
    vector = next(c["embedding"] for c in index if c["metadata"]["rule_id"] == "B.1")
    app = Assistant(Retriever(encode=lambda text: vector, chunks=index), fake_llm(*writer, max_attempts=1),
                    fake_llm(*verifier, max_attempts=1), log_path=log)
    return app, app.answer(QUESTION)


def last_row(log):
    return json.loads(log.read_text(encoding="utf-8").splitlines()[-1])


# ------------------------------------------------------------------ the steps are right

@pytest.mark.parametrize("case", CASES)
def test_the_steps_of_every_kind_of_answer(case, tmp_path):
    _, result = ask(case, tmp_path / "log.jsonl")
    steps = last_row(tmp_path / "log.jsonl")["steps"]
    assert result.status == CASES[case][2]
    assert [(s["step"], s["attempt"], s["ok"]) for s in steps] == CASES[case][3]


@pytest.mark.parametrize("case", CASES)
def test_the_steps_add_up_to_the_totals(case, tmp_path):
    _, result = ask(case, tmp_path / "log.jsonl")
    steps = last_row(tmp_path / "log.jsonl")["steps"]
    for name in ("calls", "retries", "cached_calls", "input_tokens", "output_tokens"):
        assert sum(s.get(name, 0) for s in steps) == getattr(result, name)
    assert sum(s["seconds"] for s in steps) <= result.latency_s + 0.001 * (len(steps) + 1)  # rounding


def test_a_step_counts_only_its_own_time_and_requests():
    clock = Clock()
    trace, llm = Trace(clock), fake_llm()
    llm.usage.calls, llm.usage.input_tokens = 3, 500  # from before
    with trace.step("write", llm):
        clock.now += 5
        llm.usage.calls += 1
        llm.usage.waited_s += 2
    clock.now += 10  # between two steps
    with trace.step("search"):
        clock.now += 1
    write, search = trace.steps
    assert (write["seconds"], write["calls"], write["input_tokens"], write["waited_s"]) == (5.0, 1, 0, 2)
    assert search == {"step": "search", "attempt": 1, "ok": True, "seconds": 1.0}


def test_a_failed_step_keeps_its_time_and_its_error():
    clock = Clock()
    trace = Trace(clock)
    with pytest.raises(KeyError):
        with trace.step("search"):
            clock.now += 3
            raise KeyError("x")
    assert trace.steps == [{"step": "search", "attempt": 1, "ok": False, "seconds": 3.0}]


# ------------------------------------------------------------------ nothing else changes

class NoTrace:
    """What the assistant did before: nothing is measured."""
    steps, attempt = [], 1

    @contextmanager
    def step(self, name, llm=None):
        yield


@pytest.mark.parametrize("case", CASES)
def test_the_answer_and_the_requests_are_the_same_without_a_trace(case, tmp_path, monkeypatch):
    def run():
        app, result = ask(case, None)
        found = {k: v for k, v in asdict(result).items() if k != "latency_s"}
        if found["correction"]:
            found["correction"].pop("latency_s")
        return found, app.writer.client.requests, app.verifier.client.requests
    with_trace = run()
    monkeypatch.setattr(pipeline, "Trace", NoTrace)
    assert run() == with_trace


# ------------------------------------------------------------------ privacy

@pytest.mark.parametrize("log_questions", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_steps_hold_only_known_names_and_numbers(case, log_questions, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "secret-key-123")
    monkeypatch.setattr(config, "LOG_QUESTIONS", log_questions)
    log = tmp_path / "log.jsonl"
    ask(case, log)
    for step in last_row(log)["steps"]:
        assert set(step) <= {"step", "attempt", "ok", "seconds", "waited_s", *COUNTED}
        assert step.pop("step") in STEPS
        assert all(isinstance(value, (int, float)) for value in step.values())
    assert "secret-key-123" not in log.read_text(encoding="utf-8")


# ------------------------------------------------------------------ the report

def row(status="answered", seconds=4.0, waited=0.0, day="2027-01-05", **more):
    return {"time": f"{day}T12:00:00+00:00", "status": status, "latency_s": seconds, "waited_s": waited,
            "calls": 2, "retries": 0, "input_tokens": 100, "output_tokens": 20, **more}


def step(name, seconds, attempt=1, ok=True, **more):
    return {"step": name, "attempt": attempt, "ok": ok, "seconds": seconds, **more}


def test_the_numbers_in_the_report():
    rows = [row(seconds=4, steps=[step("search", 1), step("write", 3)]),
            row(seconds=16, waited=6, steps=[step("search", 1), step("write", 15, waited_s=6)]),
            row("blocked", failed_checks=["support"], correction={"outcome": "still_blocked"},
                steps=[step("search", 1), step("write", 2), step("write", 1, attempt=2, ok=False)]),
            row("error", seconds=1, error_type="api")]
    text = report(rows, broken=2)
    lines = {line.split("  ")[0]: line.split() for line in text.splitlines()}
    assert "2 lines could not be read" in text and "4 questions" in text
    assert "answered  2/4 (50%)" in text and "blocked   1/4 (25%)" in text
    assert "Blocked because of: support 1" in text and "Errors: api 1" in text
    assert "Second chances: still_blocked 1" in text
    assert "usual 4.0s, slowest 16.0s" in text and "1 questions had to wait" in text
    # 18 seconds of work: 3 search, 3 + 9 + 2 write, 1 write again. The 6 seconds of waiting are left out.
    assert lines["write the answer"][3:] == ["3", "3.00s", "9.00s", "78%", "0"]
    assert lines["write the answer again"][4:] == ["1", "1.00s", "1.00s", "6%", "1"]
    assert "1 older questions have no steps" in text and "examples, not as statistics" in text
    assert text.index("answered, 16.0s, 6.0s of it waiting") < text.index("answered, 4.0s")


def test_reading_skips_broken_lines_and_earlier_days(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join([json.dumps(row(day="2027-01-02")), json.dumps(row()), '{"time": "2027-01-0', "[]", "",
                              json.dumps({"time": "2027-01-05T12:00:00+00:00"})]), encoding="utf-8")
    rows, broken = read_log(log, date(2027, 1, 4))
    assert (len(rows), broken) == (1, 3)
    assert "No questions" in report(*read_log(log, date(2028, 1, 1)))


def test_the_report_never_shows_words_even_if_the_log_has_them(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "LOG_QUESTIONS", True)
    log = tmp_path / "log.jsonl"
    for case in CASES:
        ask(case, log)
    assert QUESTION in log.read_text(encoding="utf-8")
    main(["--log", str(log)])
    shown = capsys.readouterr().out
    assert "7 questions" in shown and "check, code and model again" in shown and "check, code only again" in shown
    assert QUESTION not in shown and "guarantee" not in shown and shown.isascii()


def test_a_missing_log_is_explained(tmp_path):
    with pytest.raises(SystemExit, match="no log yet"):
        main(["--log", str(tmp_path / "none.jsonl")])
