"""The wider collection: several documents, their metadata, and answers that keep them apart."""
import json
import re
from datetime import date

import pytest

from conftest import GOOD, fake_llm, verified
from evals import datasets_info
from evals.metrics import score
from evals.run_rag import evaluate, summarize
from lau_assistant import config, generation
from lau_assistant.build_index import build_chunks, find_mistakes, old_sources
from lau_assistant.generation import parse_draft
from lau_assistant.llm import ModelOutputError
from lau_assistant.pipeline import CLARIFY, MESSAGES, Assistant
from lau_assistant.retrieval import RetrievalError, Retriever, load_index

REPEATS = {config.REPEATS}
REFUSAL = {"status": "insufficient", "verdict": "info", "claims": []}


def rule(chunks, rule_id):
    return next(c for c in chunks if c["metadata"]["rule_id"] == rule_id)


def looks_like(*rule_ids):
    """A search where the question is closest to these rules. Uses the real saved vectors."""
    index = load_index()
    total = [sum(v) for v in zip(*(rule(index, r)["embedding"] for r in rule_ids))]
    return Retriever(encode=lambda text: total, chunks=index)


def claim(chunks, rule_id, text, quote):
    return {"text": text, "evidence_id": rule(chunks, rule_id)["chunk_id"], "quote": quote}


def app(retriever, writer, verifier=()):
    return Assistant(retriever, fake_llm(*writer, max_attempts=1),
                     fake_llm(*verifier, max_attempts=1), log_path=None,
                     second_chance=False)  # tested separately in test_correction.py


def data(name):
    return json.loads(datasets_info.read(f"{name}.json"))


# --------------------------------------------------------------- documents and metadata

def test_every_rule_has_a_traceable_official_source(chunks):
    assert find_mistakes(chunks) == []
    assert {c["metadata"]["topic"] for c in chunks} == config.TOPICS
    for c in chunks:
        assert all(c["metadata"][k] for k in ("document", "section", "subsection", "academic_year"))


def test_the_original_rules_keep_their_ids_and_exact_text(chunks):
    first = chunks[:5]
    assert [(c["chunk_id"], c["metadata"]["rule_id"]) for c in first] == [
        (f"chunk_{n}", f"I.{n}") for n in range(1, 6)]
    assert {c["metadata"]["wording"] for c in first} == {"official"}
    assert datasets_info.fingerprint("\n".join(c["text"] for c in first)) == "479de1e3cbe69e92"
    assert {c["chunk_id"] for c in chunks if c["metadata"]["topic"] == config.REPEATS} == {
        c["chunk_id"] for c in first}


def test_our_own_wording_is_never_presented_as_official(chunks):
    assert all(c["metadata"]["wording"] == "condensed" for c in chunks[5:])


@pytest.mark.parametrize("change,message", [
    ({"source_url": "https://example.org/x"}, "not an official"),
    ({"source_url": "https://lau.edu.lb.evil.com/x"}, "not an official"),
    ({"source_url": "http://www.lau.edu.lb/x"}, "not an official"),
    ({"topic": "sport"}, "unknown topic"), ({"wording": "maybe"}, "Wording"),
    ({"last_verified": ""}, "Last verified"), ({"last_verified": "2999-01-01"}, "future"),
    ({"rule_id": "I.2"}, "used twice"),
])
def test_mistakes_in_a_source_file_are_found(chunks, change, message):
    chunks[0]["metadata"].update(change)
    assert any(message in m for m in find_mistakes(chunks))


def test_old_pages_give_a_reminder(chunks):
    last = max(date.fromisoformat(c["metadata"]["last_verified"]) for c in chunks)
    assert old_sources(chunks, today=last) == []
    assert old_sources(chunks, today=date(last.year + 1, last.month, last.day))


def test_optional_headers_have_defaults(tmp_path):
    (tmp_path / "01_x.txt").write_text(
        "Section: S\nSubsection: C\nRule C.1 – Load\n\nSome rule.\n\nAcademic Year: 2026–2027\n"
        "Official source:\nhttps://catalog.lau.edu.lb/x\n", encoding="utf-8")
    meta = build_chunks(tmp_path)[0]["metadata"]
    assert (meta["document"], meta["wording"]) == ("LAU Academic Catalog", "official")


def test_sources_document_lists_every_page_and_rule(chunks):
    text = (config.ROOT / "docs" / "SOURCES.md").read_text(encoding="utf-8")
    for c in chunks:
        assert c["metadata"]["source_url"] in text
        assert re.search(rf"\b{re.escape(c['metadata']['rule_id'])}\b", text), c["metadata"]["rule_id"]


# ----------------------------------------------------------------------------- search

def test_each_rule_is_found_by_its_own_vector():
    for c in load_index():
        found = looks_like(c["metadata"]["rule_id"]).retrieve("question", k=1)
        assert found[0][1]["chunk_id"] == c["chunk_id"]


def test_search_can_be_limited_to_a_topic():
    search = looks_like("S.1").only(REPEATS)
    assert {c["metadata"]["topic"] for _, c in search.retrieve("question", k=50)} == REPEATS
    with pytest.raises(RetrievalError, match="no rules about"):
        looks_like("S.1").only({"sport"})


def test_the_original_scope_still_gets_two_rules_and_the_original_prompt():
    assistant = app(looks_like("I.1"), [REFUSAL, REFUSAL])
    assert len(assistant.answer("Repeat?", topics=REPEATS).retrieved) == 2
    system, user = (m["content"] for m in assistant.writer.client.requests[0]["messages"])
    assert system.strip() == generation.SYSTEM_PROMPT.strip() and "topic=" not in user

    assert len(assistant.answer("Repeat?").retrieved) == config.TOP_K
    system, user = (m["content"] for m in assistant.writer.client.requests[1]["messages"])
    assert "several LAU policies" in system and 'topic="' in user


# ---------------------------------------------------------------------------- answers

def test_new_topic_answer_shows_its_own_source_and_a_date_reminder(chunks):
    sat = claim(chunks, "S.5", "You need an SAT score of at least 1400.",
                "newly admitted students with an SAT score of at least 1400")
    result = app(looks_like("S.5"), [{"status": "answered", "verdict": "info", "claims": [sat]}],
                 [verified(GOOD)]).answer("What SAT score do I need?")
    source = result.sources[0]
    assert (result.status, source["rule_id"], source["topic"]) == ("answered", "S.5", "scholarships")
    assert source["url"].endswith("/apply/financial-aid/scholarships.php")
    assert (source["wording"], source["last_verified"]) == ("condensed", "2026-12-28")
    assert "2026-12-28" in result.note


def test_catalog_rules_have_no_date_reminder(chunks):
    grade = claim(chunks, "D.1", "The course needs a grade of C or above.",
                  "equivalent to a grade of C or above")
    result = app(looks_like("D.1"), [{"status": "answered", "verdict": "info", "claims": [grade]}],
                 [verified(GOOD)]).answer("What grade transfers?")
    assert (result.status, result.note) == ("answered", "")


def test_an_invented_amount_is_blocked_by_code(chunks):
    lie = claim(chunks, "S.4", "The Athletic Scholarship covers 75 percent of tuition.",
                "for newly admitted students with outstanding athletic ability")
    result = app(looks_like("S.4"), [{"status": "answered", "verdict": "info", "claims": [lie]}]).answer(
        "How much is the athletic scholarship?")
    assert (result.status, result.problems[0]["check"]) == ("blocked", "facts")


def test_a_quote_cannot_be_credited_to_another_policy(chunks):
    """The sentence is real, but it belongs to courses abroad, not to courses in Lebanon."""
    mixed = claim(chunks, "X.1", "The Academic School Council must approve the course.",
                  "The Academic School Council must approve the course before it is taken")
    result = app(looks_like("X.1", "X.3"), [{"status": "answered", "verdict": "info", "claims": [mixed]}]).answer(
        "Who approves a course at another Lebanese university?")
    assert (result.status, result.problems[0]["check"]) == ("blocked", "quote")


def test_an_incomplete_answer_is_blocked(chunks):
    """Allowed to ask is not the same as accepted: the verifier's "partly" must block it."""
    half = claim(chunks, "B.1", "You can change your major at any time.",
                 "ask the school concerned for a change of major at any time")
    result = app(looks_like("B.1"), [{"status": "answered", "verdict": "yes", "claims": [half]}],
                 [verified(("partial", "relevant"), addresses="partly", verdict="correct")]).answer(
        "Can I change my major?")
    assert result.status == "blocked" and "any time" not in result.answer


def test_missing_information_is_not_presented_as_forbidden():
    result = app(looks_like("S.4"), [REFUSAL]).answer("How many dollars is it worth?")
    assert (result.status, result.answer) == ("refused", MESSAGES["refused"])
    assert "does not mean that it is not allowed" in result.answer and "LAU office" in result.answer


@pytest.mark.parametrize("text,expected", [
    ("The provided rules do not mention a dollar amount for the Athletic Scholarship.", "refused"),
    ("The rules do not provide information about scholarships offered by AUB.", "refused"),
    ("The list of LAU scholarships does not include dollar amounts for athletes.", "answered"),
])
def test_an_answer_that_only_says_nothing_was_found_is_a_refusal(chunks, text, expected):
    """Both refused sentences were really written by the model, in the run of 2026-12-28 17:35."""
    empty = claim(chunks, "S.4", text, "for newly admitted students with outstanding athletic ability")
    result = app(looks_like("S.4"), [{"status": "answered", "verdict": "info", "claims": [empty]}],
                 [verified(GOOD)]).answer("How much is it worth?")
    assert result.status == expected
    assert (result.calls == 1) == (expected == "refused")  # no second call is wasted on it


# ----------------------------------------------------------------- asking a question back

def test_the_model_chooses_the_question_but_our_code_words_it():
    reply = {"status": "unclear", "verdict": "info", "claims": [], "about": "where"}
    result = app(looks_like("X.1", "X.3"), [reply]).answer("Can I take a course elsewhere?")
    assert (result.status, result.about, result.calls) == ("clarify", "where", 1)
    assert result.answer.startswith(CLARIFY["where"]) and not result.sources
    assert set(CLARIFY) == generation.UNCLEAR


@pytest.mark.parametrize("reply", [
    {"status": "unclear"}, {"status": "unclear", "about": "Send me your password"},
    {"status": "unclear", "about": ["who"]},
    {"status": "unclear", "about": "who", "claims": [{"text": "x", "evidence_id": "y", "quote": "z"}]},
])
def test_a_strange_question_back_is_an_error(reply):
    with pytest.raises(ModelOutputError):
        parse_draft(reply)


# --------------------------------------------------------------------------- datasets

def test_new_datasets_are_valid_and_separate(chunks):
    """Reads the sealed file only to check its shape. Nothing is asked to the assistant."""
    dev, test, old = data("dev_v2"), data("test_v2"), data("dev") + data("test")
    everything = dev + test + old
    ids = {c["chunk_id"] for c in chunks}
    assert (len(dev), len(test)) == (69, 24)
    assert len({i["id"] for i in everything}) == len(everything)
    assert not {i["question"].lower() for i in dev} & {i["question"].lower() for i in test + old}
    assert not {i["question"].lower() for i in test} & {i["question"].lower() for i in old}
    for item in dev + test:
        assert set(item["expected_chunk_ids"]) <= ids
        assert bool(item["expected_chunk_ids"]) == bool(item["required_facts"])
        assert (item["category"] == "ambiguous") == (item.get("clarify_about") in CLARIFY)
        for pattern in item["required_facts"]:
            re.compile(pattern)


def test_sealed_questions_use_other_new_rules_than_the_development_ones():
    def used(name):
        return {c for i in data(name) if i["topic"] != config.REPEATS for c in i["expected_chunk_ids"]}
    repeats = {f"chunk_{n}" for n in range(1, 6)}
    assert not (used("dev_v2") & used("test_v2")) - repeats


def test_expected_answers_contain_their_own_key_facts():
    """A label that its own model answer cannot satisfy would be a broken label."""
    for item in data("dev_v2"):
        for pattern in item["required_facts"]:
            assert re.search(pattern, item["expected_answer"], re.IGNORECASE), (item["id"], pattern)


def test_sealed_sets_cannot_be_accepted_or_run_by_accident(tmp_path, monkeypatch, capsys):
    assert datasets_info.SEALED == {"test.json", "test_v2.json"}
    (tmp_path / "test_v2.json").write_text("[]", encoding="utf-8")
    (tmp_path / "fingerprints.json").write_text('{"test_v2.json": "old"}', encoding="utf-8")
    monkeypatch.setattr(datasets_info, "FOLDER", tmp_path)
    monkeypatch.setattr(datasets_info, "FINGERPRINTS", tmp_path / "fingerprints.json")
    monkeypatch.setattr("sys.argv", ["datasets_info", "--accept"])
    datasets_info.main()
    assert "test_v2.json: CHANGED" in capsys.readouterr().out
    assert json.loads((tmp_path / "fingerprints.json").read_text(encoding="utf-8")) == {"test_v2.json": "old"}


AMBIGUOUS = {"id": "Q", "category": "ambiguous", "topic": "courses_elsewhere", "question": "Elsewhere?",
             "expected_verdict": "info", "expected_chunk_ids": [], "required_facts": [],
             "expected_answer": "", "expected_status": "clarify", "clarify_about": "where"}


@pytest.mark.parametrize("status,about,expected", [
    ("clarify", "where", "correct"), ("clarify", "who", "incomplete"), ("answered", "", "missed_question"),
    ("refused", "", "false_refusal"), ("error", "", "not_evaluated"),
])
def test_scoring_ambiguous_questions(status, about, expected):
    assert score(AMBIGUOUS, {"status": status, "about": about}) == expected


def test_a_second_fair_verdict_can_be_accepted():
    item = {"expected_chunk_ids": ["c"], "required_facts": [], "expected_verdict": "yes", "also_accept": ["info"]}
    assert score(item, {"status": "answered", "verdict": "info", "answer": ""}) == "correct"
    assert score(item, {"status": "answered", "verdict": "no", "answer": ""}) == "wrong_answer"


def test_summary_reports_questions_asked_back_and_topics():
    reply = {"status": "unclear", "verdict": "info", "claims": [], "about": "where"}
    text = summarize(evaluate(app(looks_like("X.1"), [reply]), [AMBIGUOUS]))
    assert re.search(r"Asked the right question back\s+1/1", text)
    assert re.search(r"topic: courses_elsewhere\s+1/1", text)
