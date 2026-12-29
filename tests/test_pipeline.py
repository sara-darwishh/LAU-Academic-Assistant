import json

import pytest
from openai import APIConnectionError

from conftest import GOOD, REQUEST, api_error, fake_llm, verified
from lau_assistant import config
from lau_assistant.generation import Claim, Draft
from lau_assistant.pipeline import MESSAGES, Assistant, compose
from lau_assistant.retrieval import Retriever, load_index

WF = {"text": "A WF counts as a repeat.", "evidence_id": "chunk_1",
      "quote": "A WF in a course counts as a repeat."}
GPA = {"text": "Only the latest grade counts toward the cumulative and major GPA.", "evidence_id": "chunk_1",
       "quote": "only the latest grade earned in the course will be included"}
ANSWER = {"status": "answered", "verdict": "yes", "claims": [WF]}
OK = verified(GOOD, verdict="correct")
REFUSAL = {"status": "insufficient", "verdict": "info", "claims": []}


def assistant(retriever, writer=(), verifier=(), log_path=None):
    return Assistant(retriever, fake_llm(*writer, max_attempts=2),
                     fake_llm(*verifier, max_attempts=2), log_path=log_path,
                     second_chance=False)  # tested separately in test_correction.py


# ------------------------------------------------------------------ normal results

def test_verified_answer(retriever, chunks):
    result = assistant(retriever, [ANSWER], [OK]).answer("Does a WF count?")
    assert (result.status, result.answer) == ("answered", "Yes. A WF counts as a repeat.")
    assert (result.calls, result.retries, result.input_tokens) == (2, 0, 200)
    assert result.claims == [WF]


def test_sources_come_from_our_data_and_keep_every_quote(retriever, chunks):
    draft = {"status": "answered", "verdict": "info", "claims": [WF, GPA]}
    result = assistant(retriever, [draft], [verified(GOOD, GOOD)]).answer("What are the rules?")
    assert len(result.sources) == 1
    assert result.sources[0]["url"] == chunks[0]["metadata"]["source_url"]
    assert result.sources[0]["quotes"] == [WF["quote"], GPA["quote"]]


def test_refusal_makes_no_second_call(retriever):
    result = assistant(retriever, [REFUSAL]).answer("Can I register for 21 credits?")
    assert (result.status, result.answer, result.calls) == ("refused", MESSAGES["refused"], 1)


@pytest.mark.parametrize("verdict,text,expected", [
    ("no", "No, you cannot.", "No, you cannot."), ("no", "You cannot.", "No. You cannot."),
    ("no", "No student may do this.", "No. No student may do this."), ("info", "Two times.", "Two times."),
])
def test_compose(verdict, text, expected):
    assert compose(Draft("answered", verdict, [Claim(text, "c", "q")])) == expected


# ------------------------------------------------------------------------ blocking

def test_true_but_irrelevant_answer_is_blocked(retriever):
    """Sara's example: the claim is right, but it does not answer the question."""
    draft = {"status": "answered", "verdict": "info", "claims": [GPA]}
    app = assistant(retriever, [draft], [verified(("supported", "irrelevant"), addresses="no")])
    result = app.answer("What GPA must I maintain to keep my scholarship?")
    assert result.status == "blocked" and "latest grade" not in result.answer
    assert "may not answer exactly what you asked" in result.reason


def test_invented_answer_is_blocked_without_a_second_call(retriever):
    lie = {**WF, "text": "You need a 3.0 GPA to keep your scholarship."}
    result = assistant(retriever, [{**ANSWER, "claims": [lie]}]).answer("Scholarship GPA?")
    assert (result.status, result.calls) == ("blocked", 1)
    assert "3.0" not in result.answer + result.reason
    assert result.problems[0]["check"] == "facts" and result.claims == [lie]


def test_one_bad_claim_blocks_the_whole_answer(retriever):
    app = assistant(retriever, [{**ANSWER, "claims": [WF, GPA]}],
                    [verified(GOOD, ("partial", "relevant"), verdict="correct")])
    result = app.answer("Does a WF count?")
    assert result.status == "blocked" and WF["text"] not in result.answer


# ------------------------------------------------------- failures are not refusals

@pytest.mark.parametrize("writer,verifier,error_type", [
    ([api_error(401)], [], "api"),
    ([api_error(503), api_error(503)], [], "api"),
    ([APIConnectionError(request=REQUEST)] * 2, [], "api"),
    ([ANSWER], [api_error(401)], "api"),
    (["bad", "bad"], [], "invalid_model_response"),
    ([ANSWER], [{}, {}], "invalid_model_response"),
])
def test_failures_have_their_own_type(retriever, writer, verifier, error_type):
    result = assistant(retriever, writer, verifier).answer("Does a WF count?")
    assert (result.status, result.error_type, result.answer) == ("error", error_type, MESSAGES["error"])
    assert result.error and not result.sources


def test_search_failure_is_reported_and_uses_no_api_calls():
    def broken(text):
        raise OSError("no model")
    result = assistant(Retriever(encode=broken, chunks=load_index())).answer("Does a WF count?")
    assert (result.status, result.error_type, result.calls) == ("error", "retrieval", 0)


def test_retries_are_counted(retriever):
    result = assistant(retriever, [api_error(503), REFUSAL]).answer("Tuition?")
    assert (result.status, result.calls, result.retries) == ("refused", 2, 1)
    assert result.waited_s >= 1


@pytest.mark.parametrize("question", ["", "  ", None, "x" * 501])
def test_bad_questions_are_rejected(retriever, question):
    with pytest.raises(ValueError):
        assistant(retriever).answer(question)


def test_writer_and_verifier_share_one_rate_limit(retriever, monkeypatch):
    for name, value in (("LLM_API_KEY", "k"), ("LLM_BASE_URL", "http://x"),
                        ("LLM_MODEL", "m"), ("VERIFIER_MODEL", "m")):
        monkeypatch.setattr(config, name, value)
    app = Assistant(retriever)
    assert app.writer.limiter is app.verifier.limiter and app.writer.limiter.per_minute > 0


# ----------------------------------------------------------------- cost
def test_cost_is_unknown_for_two_different_models(retriever, monkeypatch):
    monkeypatch.setattr(config, "PRICE_INPUT_PER_M", 1.0)
    monkeypatch.setattr(config, "PRICE_OUTPUT_PER_M", 1.0)
    app = assistant(retriever, [ANSWER, ANSWER], [OK, OK])
    assert app.answer("Does a WF count?").cost_usd == pytest.approx(240 / 1_000_000)
    app.verifier.model = "another"
    assert app.answer("Does a WF count?").cost_usd is None
