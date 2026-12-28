"""The one second chance for a blocked answer. Every test uses fake model replies."""
import json
from pathlib import Path

import pytest
from openai import APIConnectionError

from conftest import GOOD, REQUEST, api_error, fake_llm, verified
from evals.run_rag import evaluate, summarize
from lau_assistant import config, pipeline
from lau_assistant.pipeline import MESSAGES, Assistant
from test_topics import claim, looks_like

QUESTION = "Can I change my major during my second year?"
OK = verified(GOOD, verdict="correct")
PARTLY = verified(("partial", "relevant"), addresses="partly", verdict="correct")
REASON = "Acceptance is not guaranteed, and the answer does not say so."
PARTLY["claims"][0]["reason"] = REASON


def answered(*claims, verdict="yes"):
    return {"status": "answered", "verdict": verdict, "claims": list(claims)}


@pytest.fixture
def short(chunks):
    return answered(claim(chunks, "B.1", "You can ask for a change of major at any time.",
                          "ask the school concerned for a change of major at any time"))


@pytest.fixture
def full(chunks):
    return answered(claim(chunks, "B.1", "You can ask at any time, but asking does not guarantee acceptance.",
                          "Asking does not guarantee acceptance."))


def app(writer, verifier, rule="B.1", **options):
    options.setdefault("log_path", None)
    return Assistant(looks_like(rule), fake_llm(*writer, max_attempts=1),
                     fake_llm(*verifier, max_attempts=1), **options)


def sent(llm, number):
    return "\n".join(m["content"] for m in llm.client.requests[number]["messages"])


# ------------------------------------------------------------------ a successful correction

def test_a_missing_condition_is_added_and_everything_is_checked_again(short, full):
    assistant = app([short, full], [PARTLY, OK])
    result = assistant.answer(QUESTION)
    assert result.status == "answered" and "does not guarantee acceptance" in result.answer
    assert result.correction["outcome"] == "passed" and result.problems == []
    # The checker saw the NEW answer, with the same complete prompt as the first time.
    first, second = (assistant.verifier.client.requests[n]["messages"] for n in (0, 1))
    assert first[0] == second[0]
    assert "does not guarantee acceptance." in second[1]["content"].split("<cited_rule>")[0]


def test_the_model_gets_the_exact_reasons_and_its_rejected_answer(short, full):
    assistant = app([short, full], [PARTLY, OK])
    assistant.answer(QUESTION)
    request = sent(assistant.writer, 1)
    assert REASON in request and "[support]" in request and "[addresses]" in request
    assert short["claims"][0]["text"] in request.split("<rejected_answer>")[1]


def test_a_failed_code_check_can_be_corrected_too(chunks, short, full):
    invented = answered({**short["claims"][0], "text": "You need a 3.7 GPA to change your major."})
    assistant = app([invented, full], [OK])
    result = assistant.answer(QUESTION)
    assert result.status == "answered" and "3.7" not in result.answer
    assert result.correction["original"]["problems"][0]["check"] == "facts"
    assert "3.7" in sent(assistant.writer, 1).split("<problems>")[1]


# --------------------------------------------------------------- corrections that must fail

def test_only_one_attempt_even_if_it_would_work_the_next_time(short, full):
    assistant = app([short, short, full], [PARTLY, PARTLY, OK])
    result = assistant.answer(QUESTION)
    assert (result.status, result.correction["outcome"]) == ("blocked", "still_blocked")
    assert len(assistant.writer.client.requests) == len(assistant.verifier.client.requests) == 2
    assert result.answer == MESSAGES["blocked"] and short["claims"][0]["text"] not in result.answer


@pytest.mark.parametrize("change,check", [
    ({"text": "You can change major with a 2.9 GPA."}, "facts"),                    # invented number
    ({"quote": "LAU accepts every request to change major"}, "quote"),              # invented proof
    ({"evidence_id": "chunk_999"}, "evidence_id"),                                  # rule never shown
    ({"text": "Asking guarantees acceptance.", "quote": "Asking does not guarantee acceptance."}, "reversed"),
])
def test_a_wrong_correction_is_caught_by_the_same_code_checks(short, change, check):
    wrong = answered({**short["claims"][0], **change})
    assistant = app([short, wrong], [PARTLY])  # a second verifier call would crash: code stops it first
    result = assistant.answer(QUESTION)
    assert (result.status, result.correction["outcome"]) == ("blocked", "still_blocked")
    assert check in {p["check"] for p in result.problems}


@pytest.mark.parametrize("report,check", [
    (verified(("partial", "relevant"), verdict="correct"), "support"),
    (verified(("supported", "irrelevant"), verdict="correct"), "relevance"),
    (verified(GOOD, addresses="partly", verdict="correct"), "addresses"),
    (verified(GOOD, verdict="incorrect"), "verdict"),
])
def test_every_verifier_label_can_still_block_a_correction(short, full, report, check):
    result = app([short, full], [PARTLY, report]).answer(QUESTION)
    assert result.status == "blocked" and [p["check"] for p in result.problems] == [check]


@pytest.mark.parametrize("reply", [
    {"status": "insufficient", "verdict": "info", "claims": []},
    {"status": "unclear", "verdict": "info", "claims": [], "about": "which_major"},
])
def test_giving_up_keeps_the_original_answer_blocked(short, reply):
    result = app([short, reply], [PARTLY]).answer(QUESTION)
    assert (result.status, result.correction["outcome"]) == ("blocked", "gave_up")
    assert [p["detail"] for p in result.problems][0] == f"partial: {REASON}"


# --------------------------------------------------------------------------------- failures

def test_a_badly_formed_correction_stays_blocked(short):
    result = app([short, "not json", "still not json"], [PARTLY]).answer(QUESTION)
    assert (result.status, result.correction["outcome"]) == ("blocked", "invalid_reply")


@pytest.mark.parametrize("failure", [api_error(503), api_error(401), APIConnectionError(request=REQUEST)])
@pytest.mark.parametrize("where", ["writer", "verifier"])
def test_an_api_failure_is_an_error_and_never_shows_an_unchecked_answer(short, full, failure, where):
    writer, verifier = ([short, failure], [PARTLY]) if where == "writer" else ([short, full], [PARTLY, failure])
    result = app(writer, verifier).answer(QUESTION)
    assert (result.status, result.error_type) == ("error", "api")
    assert result.correction["outcome"] == "api_error" and result.answer == MESSAGES["error"]
    assert not result.sources and not result.claims
    json.dumps(result.correction)  # an exception object inside would break the report


# --------------------------------------------------------------- when it must not happen

def test_good_answers_and_refusals_cost_nothing_extra(full):
    assert app([full], [OK]).answer(QUESTION).correction is None
    refusal = {"status": "insufficient", "verdict": "info", "claims": []}
    assert app([refusal], []).answer(QUESTION).correction is None


def test_the_original_five_rules_alone_behave_as_before(chunks):
    wf = answered(claim(chunks, "I.1", "A WF counts as a repeat.", "A WF in a course counts as a repeat."))
    result = app([wf], [PARTLY], rule="I.1", topics={config.REPEATS}).answer("Does a WF count?")
    assert (result.status, result.correction, result.calls) == ("blocked", None, 2)


def test_it_can_be_switched_off_for_a_comparison(short):
    result = app([short], [PARTLY], second_chance=False).answer(QUESTION)
    assert (result.status, result.correction, result.calls) == ("blocked", None, 2)


# ------------------------------------------------------------------------ records and logs

def test_both_answers_and_the_extra_cost_are_kept(short, full, monkeypatch):
    monkeypatch.setattr(config, "PRICE_INPUT_PER_M", 1.0)
    monkeypatch.setattr(config, "PRICE_OUTPUT_PER_M", 1.0)
    result = app([short, full], [PARTLY, OK]).answer(QUESTION)
    record = result.correction
    assert record["original"]["claims"] == short["claims"] and record["corrected"]["claims"] == full["claims"]
    assert (record["calls"], record["input_tokens"], record["output_tokens"]) == (2, 200, 40)
    assert (result.calls, result.input_tokens) == (4, 400)
    assert record["cost_usd"] == pytest.approx(240 / 1_000_000) == pytest.approx(result.cost_usd / 2)
    assert 0 <= record["latency_s"] <= result.latency_s


def test_logs_have_numbers_but_no_text_and_no_key(short, full, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "secret-key-123")
    path = tmp_path / "log.jsonl"
    app([short, full], [PARTLY, OK], log_path=path).answer(QUESTION)
    app([short, api_error(401, "bad key secret-key-123")], [PARTLY], log_path=path).answer(QUESTION)
    text = path.read_text(encoding="utf-8")
    good, bad = (json.loads(line)["correction"] for line in text.splitlines())
    assert (good["outcome"], good["calls"], good["reasons"]) == ("passed", 2, ["addresses", "support"])
    assert bad["outcome"] == "api_error"
    assert "secret-key-123" not in text and "major" not in text and REASON not in text


def test_the_evaluation_reports_success_rate_and_extra_cost(chunks, short, full):
    item = {"id": "Q", "category": "answerable", "topic": "change_of_major", "question": QUESTION,
            "expected_verdict": "yes", "expected_chunk_ids": [full["claims"][0]["evidence_id"]],
            "required_facts": ["guarantee"], "expected_answer": ""}
    rows = evaluate(app([short, full, short, short], [PARTLY, OK, PARTLY, PARTLY]), [item, {**item, "id": "R"}])
    text = summarize(rows)
    assert "Blocked answers that were corrected 1/2" in text and "Corrected answers scored correct   1/1" in text
    assert "Extra: 4 requests (0 retries), 400 tokens in, 80 out" in text
    json.dumps(rows)


def test_the_browser_learns_about_the_correction_but_never_sees_the_rejected_draft(short, full):
    from api import public_answer
    assistant = app([short, full, short, short], [PARTLY, OK, PARTLY, PARTLY])
    passed, blocked = (public_answer(assistant.answer(QUESTION), assistant.retriever.chunks) for _ in range(2))
    assert passed["corrected"] and "correction" not in passed
    assert not blocked["corrected"] and blocked["claims"] == []
    assert short["claims"][0]["text"] not in json.dumps([passed, blocked])


def test_the_correction_uses_the_unchanged_checker():
    source = Path(pipeline.__file__).read_text(encoding="utf-8")
    assert source.count("find_problems(self.verifier, question, ") == 2  # first answer, corrected answer
