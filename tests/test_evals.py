import csv
import json
import subprocess
import sys

import pytest

from conftest import GOOD, api_error, fake_llm, verified
from evals import datasets_info, review_summary, run_grounding
from evals.metrics import (citation_counts, completeness, confusion, interval, recall_at,
                           reciprocal_rank, score)
from evals.run_rag import REVIEW_COLUMNS, evaluate, summarize, write_review_sheet
from evals.run_retrieval import measure
from lau_assistant import config
from lau_assistant.pipeline import Assistant

ITEM = {"id": "X", "category": "answerable", "question": "Does a WF count?", "expected_verdict": "yes",
        "expected_chunk_ids": ["chunk_1"], "required_facts": ["WF"], "expected_answer": "Yes."}
CLAIM = {"text": "A WF counts as a repeat.", "evidence_id": "chunk_1",
         "quote": "A WF in a course counts as a repeat."}
REPLY = {"status": "answered", "verdict": "yes", "claims": [CLAIM]}
OK = verified(GOOD, verdict="correct")


def result(status="answered", verdict="yes", answer="A WF counts.", cited=("chunk_1",)):
    return {"status": status, "verdict": verdict, "answer": answer,
            "sources": [{"chunk_id": c} for c in cited]}


# ------------------------------------------------------------------------- metrics

@pytest.mark.parametrize("item,res,expected", [
    (ITEM, result(), "correct"),
    (ITEM, result(verdict="no"), "wrong_answer"),
    (ITEM, result(answer="It counts."), "incomplete"),
    (ITEM, result("refused"), "false_refusal"),
    (ITEM, result("blocked"), "false_refusal"),
    (ITEM, result("error"), "not_evaluated"),
    ({**ITEM, "expected_chunk_ids": []}, result(), "wrong_answer"),
    ({**ITEM, "expected_chunk_ids": []}, result("refused"), "correct"),
    ({**ITEM, "expected_chunk_ids": []}, result("error"), "not_evaluated"),
])
def test_score(item, res, expected):
    assert score(item, res) == expected


def test_retrieval_metrics():
    assert recall_at(["b", "a", "c"], ["a"], 1) == 0
    assert recall_at(["b", "a", "c"], ["a", "c"], 2) == 0.5
    assert reciprocal_rank(["b", "a"], ["a"]) == 0.5
    assert reciprocal_rank(["b"], ["a"]) == 0
    assert measure([(["a"], ["b", "a"]), (["b"], ["b", "a"])])["mrr"] == 0.75


def test_citations_and_completeness():
    assert citation_counts(ITEM, result(cited=("chunk_1", "chunk_2"))) == (1, 2, 1)
    either = {**ITEM, "expected_chunk_ids": ["chunk_1", "chunk_4"], "any_chunk": True}
    assert citation_counts(either, result(cited=("chunk_4",))) == (1, 1, 1)
    assert completeness({"required_facts": ["WI", "WP"]}, "Only WI is mentioned") == (1, 2)


def test_ten_out_of_ten_is_not_certainty():
    low, high = interval(10, 10)
    assert 0.70 < low < 0.75 and high == 1


def test_confusion_matrix():
    pairs = [(True, True)] * 3 + [(True, False)] + [(False, True)] * 2 + [(False, False)] * 4
    m = confusion(pairs)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 2, 4)
    assert (m["accuracy"], m["precision"], m["recall"]) == (0.7, 0.6, 0.75)
    assert m["f1"] == pytest.approx(2 / 3)


def test_accepting_everything_has_no_precision_and_zero_recall():
    m = confusion([(True, False)] * 2 + [(False, False)] * 8)
    assert (m["accuracy"], m["precision"], m["recall"]) == (0.8, None, 0)


# ------------------------------------------------------------------------ datasets

def test_no_dataset_was_changed_silently():
    """If this fails, someone edited a dataset. Read evals/datasets_info.py first."""
    recorded = json.loads(datasets_info.read("fingerprints.json"))
    names = {p.name for p in datasets_info.FOLDER.glob("*.json")} - {"fingerprints.json"}
    assert names == set(recorded)
    for name, mark in recorded.items():
        assert datasets_info.fingerprint(datasets_info.read(name)) == mark, name


def test_changed_dataset_is_refused(tmp_path, monkeypatch):
    (tmp_path / "dev.json").write_text("[]", encoding="utf-8")
    (tmp_path / "fingerprints.json").write_text('{"dev.json": "old"}', encoding="utf-8")
    monkeypatch.setattr(datasets_info, "FOLDER", tmp_path)
    with pytest.raises(SystemExit, match="changed"):
        datasets_info.load("dev.json")


def test_datasets_are_valid_and_separate():
    dev, test = (json.loads(datasets_info.read(f"{n}.json")) for n in ("dev", "test"))
    chunk_ids = {c["chunk_id"] for c in json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))}
    ids = [i["id"] for i in dev + test]
    assert (len(dev), len(test), len(set(ids))) == (69, 24, 93)
    assert not {i["question"].lower() for i in dev} & {i["question"].lower() for i in test}
    for item in dev + test:
        assert set(item["expected_chunk_ids"]) <= chunk_ids
        assert item["expected_verdict"] in {"yes", "no", "info"}
        assert bool(item["expected_chunk_ids"]) == bool(item["required_facts"])


@pytest.mark.parametrize("extra,message", [([], "sealed"), (["--final", "--limit", "3"], "complete")])
def test_the_sealed_test_set_is_protected(extra, message):
    run = subprocess.run([sys.executable, "-m", "evals.run_rag", "--split", "test", *extra],
                         cwd=config.ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and message in run.stderr


# ----------------------------------------------------------- testing the checker

def grounding(chunks, *replies, name="grounding_cases.json"):
    cases, _ = run_grounding.load_cases(name)
    return run_grounding.run(cases[:len(replies)] if replies else cases, chunks,
                             fake_llm(*replies, max_attempts=1) if replies else None)


def test_original_28_cases(chunks):
    rows = grounding(chunks)
    data = run_grounding.report(rows, "code")
    assert (len(rows), data["tp"] + data["fn"], data["tn"] + data["fp"]) == (28, 18, 10)
    assert data["wrongly_blocked"] == []
    assert data["tp"] >= 8  # never worse than the first version


def test_every_category_has_a_group(chunks):
    for name in ("grounding_cases.json", "answer_cases.json"):
        for row in grounding(chunks, name=name):
            assert not row["should_reject"] or row["category"] in run_grounding.CATEGORIES


def test_reports_stay_pending_without_the_llm(chunks):
    rows = grounding(chunks)
    for layer in ("llm", "combined"):
        assert "PENDING" in run_grounding.report(rows, layer)["status"]


def test_all_three_layers_and_api_errors(chunks):
    """Case 1 passes, case 2 is rejected by the LLM, case 3 has an API error."""
    no = verified(("unsupported", "relevant"), verdict="incorrect")
    rows = grounding(chunks, verified(GOOD), no, api_error(401))
    assert [r["rejected"]["llm"] for r in rows] == [False, True, None]
    data = run_grounding.report(rows, "llm")
    assert (data["status"], data["evaluated"], data["not_evaluated"]) == ("PARTIAL", 2, 1)
    assert data["fp"] == 1  # case 2 is a good claim, so rejecting it is a false positive


# --------------------------------------------------------------- full evaluation

def test_api_errors_stay_out_of_the_score(retriever):
    app = Assistant(retriever, fake_llm(REPLY, "bad", "bad"), fake_llm(OK), log_path=None)
    rows = evaluate(app, [ITEM, {**ITEM, "id": "Y"}])
    assert [r["outcome"] for r in rows] == ["correct", "not_evaluated"]
    text = summarize(rows)
    assert "Evaluated 1 of 2" in text and "1/1 = 100.0%" in text
    assert "'invalid_model_response': 1" in text


def test_evaluation_stops_when_the_api_is_down(retriever):
    app = Assistant(retriever, fake_llm(*[api_error(401)] * 9), fake_llm(), log_path=None)
    rows = evaluate(app, [ITEM] * 9)
    assert len(rows) == 3
    assert "not reached: 6" in summarize(rows, 9)


def test_review_sheet_separates_machine_and_human(retriever, tmp_path):
    app = Assistant(retriever, fake_llm(REPLY, REPLY), fake_llm(OK, OK), log_path=None)
    path = tmp_path / "sheet.csv"
    write_review_sheet(path, evaluate(app, [ITEM, {**ITEM, "question": "=1+1 Does a WF count?"}]))
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == REVIEW_COLUMNS
    assert rows[0]["AUTO_score"] == "correct" and CLAIM["quote"] in rows[0]["claims_and_quotes"]
    assert all(rows[0][c] == "" for c in REVIEW_COLUMNS if c.startswith("HUMAN_"))
    assert rows[1]["question"].startswith("'=")  # Excel must not run it as a formula

    rows[0]["HUMAN_correct (y/n)"], rows[1]["HUMAN_correct (y/n)"] = "y", "n"
    text = review_summary.summarize(rows)
    assert "Correct (human)                    1/2" in text
    assert "Automatic score agrees with you    1/2" in text
