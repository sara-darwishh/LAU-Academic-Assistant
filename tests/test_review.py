import csv
import json

import pytest

from evals import review
from evals.run_rag import REVIEW_COLUMNS


def row(number, score="correct", status="answered"):
    return {**dict.fromkeys(REVIEW_COLUMNS, ""), "id": f"Q{number}", "AUTO_score": score,
            "AUTO_status": status, "claims_and_quotes": '1. A WF counts.  [chunk_1: "A WF"]'}


@pytest.fixture
def sheet(tmp_path):
    rows = [row(1), row(2, "wrong_answer"), row(3, status="clarify")]
    path = tmp_path / "sheet.csv"
    review.save(path, rows)
    path.with_suffix(".json").write_text(json.dumps({"rows": [
        {"item": {"id": r["id"]}, "result": {"retrieved": [{"chunk_id": "chunk_1"}]}} for r in rows]}), encoding="utf-8")
    return path


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {r["id"]: r for r in csv.DictReader(file)}


def answer(monkeypatch, *replies):
    replies = iter(replies)
    monkeypatch.setattr("builtins.input", lambda text: next(replies))


def test_every_doubtful_answer_and_a_repeatable_sample():
    rows = [row(n) for n in range(50)] + [row(90, "wrong_answer"), row(91, "false_refusal"), row(92, "not_evaluated")]
    chosen = review.choose(rows, sample=10)
    assert chosen[:2] == ["Q90", "Q91"] and len(set(chosen)) == 12 and "Q92" not in chosen
    assert chosen == review.choose(rows, sample=10)


def test_every_answer_that_needed_a_second_chance_is_reviewed():
    rows = [row(n) for n in range(30)] + [row(90, "wrong_answer")]
    chosen = review.choose(rows, sample=5, corrected={"Q7", "Q90"})
    assert chosen[:2] == ["Q90", "Q7"] and len(chosen) == len(set(chosen)) == 7


def test_stop_and_continue_keeps_finished_judgements(sheet, monkeypatch, capsys):
    answer(monkeypatch, "maybe", "r", "n", "y", "y", "wrong grade", "y", "q")
    review.main([str(sheet)])
    saved = read(sheet)
    assert saved["Q2"]["HUMAN_correct (y/n)"] == "n" and saved["Q2"]["HUMAN_notes"] == "wrong grade"
    assert "Page: https://" in capsys.readouterr().out
    unfinished = [r for r in saved.values() if not r["HUMAN_correct (y/n)"]]
    assert len(unfinished) in {1, 2}

    answer(monkeypatch, *["y"] * 6)
    review.main([str(sheet)])
    saved = read(sheet)
    assert all(r["HUMAN_correct (y/n)"] for r in saved.values())
    assert saved["Q2"]["HUMAN_correct (y/n)"] == "n"          # not overwritten
    assert saved["Q3"]["HUMAN_quotes_support_claims (y/n)"] == ""  # there were no quotes to judge


def test_a_rule_that_search_missed_can_be_read(sheet, monkeypatch, capsys):
    report = json.loads(sheet.with_suffix(".json").read_text(encoding="utf-8"))
    report["rows"][1]["item"]["expected_chunk_ids"] = ["chunk_3"]
    sheet.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
    answer(monkeypatch, "r", "q")
    review.main([str(sheet)])
    shown = capsys.readouterr().out
    assert "[chunk_3]" in shown and "missed" not in shown


def test_the_expected_answer_is_not_shown(sheet, monkeypatch, capsys):
    rows = list(read(sheet).values())
    rows[1]["expected_answer"] = "SECRET LABEL"
    review.save(sheet, rows)
    answer(monkeypatch, "q")
    review.main([str(sheet)])
    assert "SECRET LABEL" not in capsys.readouterr().out
