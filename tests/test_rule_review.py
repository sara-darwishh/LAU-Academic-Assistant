"""The review sheet must show every rule as it is now, and must never claim a review by itself."""
import re

from evals.make_rule_review import FIELDS, HUMAN, PATH, QUESTIONS, TODO, make_rows, read
from lau_assistant import config


def test_the_sheet_shows_every_rule_as_it_is_now(chunks):
    saved = read()
    assert [r["rule"] for r in saved] == [c["metadata"]["rule_id"] for c in chunks]
    assert make_rows(chunks, saved) == saved, "Run: python -m evals.make_rule_review"
    assert set(QUESTIONS) <= {r["rule"] for r in saved}


def test_the_number_of_reviewed_rules_in_the_guide_is_true():
    done = [r for r in read() if r["status"] != TODO]
    assert all(r["reviewer"] and r["review_date"] for r in done)
    guide = (config.ROOT / "docs" / "RULE_REVIEW.md").read_text(encoding="utf-8")
    assert re.search(r"Status: (\d+) of (\d+)", guide).groups() == (str(len(done)), str(len(read())))


def test_a_new_sheet_has_no_decisions(chunks):
    for row in make_rows(chunks):
        assert list(row) == FIELDS and row["status"] == TODO
        assert not any(row[name] for name in HUMAN if name != "status")


def test_a_review_stays_until_the_rule_changes(chunks):
    rows = make_rows(chunks[:2])
    rows[0].update(status="reviewed", reviewer="LAU student 1", notes="fine")
    assert make_rows(chunks[:2], rows)[0]["status"] == "reviewed"
    changed = [{**chunks[0], "text": chunks[0]["text"] + " New words."}, chunks[1]]
    again = make_rows(changed, rows)[0]
    assert again["status"] == TODO and not again["reviewer"]
    assert "LAU student 1" in again["notes"] and "changed after this review" in again["notes"]


def test_windows_line_ends_change_nothing(tmp_path):
    path = tmp_path / "review.csv"
    path.write_bytes(PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert read(path) == read()
