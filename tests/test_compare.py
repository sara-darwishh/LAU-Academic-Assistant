import json

import pytest

from evals import compare, datasets_info
from evals.compare import chance, describe

ITEM = {"question": "Q?", "expected_verdict": "yes", "expected_chunk_ids": ["c1"], "required_facts": ["WF"]}
ITEMS = {i: {**ITEM, "id": i} for i in "ABCDE"}


def result(status="answered", verdict="yes", answer="WF", found=("c1",), checks=(), error=""):
    return {"status": status, "verdict": verdict, "answer": answer, "about": "", "error_type": error,
            "retrieved": [{"chunk_id": c} for c in found], "problems": [{"check": c} for c in checks]}


def report(results, split="dev_v2", **settings):
    return {"settings": {"split": split, **settings},
            "rows": [{"item": ITEMS[i], "result": r} for i, r in results.items()]}


GOOD, WRONG = result(), result(verdict="no")
BLOCKED, LOST = result("blocked", checks=["support"]), result("refused", found=("c9",))


def test_improvements_and_regressions_are_kept_apart():
    c = compare.compare(report({"A": GOOD, "B": WRONG, "C": BLOCKED, "D": BLOCKED, "E": GOOD}),
                        report({"A": WRONG, "B": GOOD, "C": BLOCKED, "D": LOST, "E": GOOD}), ITEMS)
    ids = {k: [x["id"] for x in c[k]] for k in ("regressed", "improved", "still_failing", "other_reason", "still_correct")}
    assert ids == {"regressed": ["A"], "improved": ["B"], "still_failing": ["C"], "other_reason": ["D"],
                   "still_correct": ["E"]}
    assert (c["correct"]["old"], c["correct"]["new"], c["compared"]) == (2, 2, 5)
    text = describe(c)
    assert "Worse: 1   Better: 1   Unchanged: 3 (1 correct in both runs, 2 failing in both)" in text
    assert "STILL CORRECT" not in text and "UNCHANGED, STILL CORRECT: 1" in describe(c, everything=True)


def test_a_smaller_mistake_is_an_improvement_but_not_a_correct_answer():
    c = compare.compare(report({"A": WRONG}), report({"A": BLOCKED}), ITEMS)
    assert [x["id"] for x in c["improved"]] == ["A"] and c["correct"]["newly_correct"] == 0


@pytest.mark.parametrize("res,why", [
    (LOST, "search: a needed rule was not found"), (BLOCKED, "checker: blocked by support"),
    (result("refused"), "writer: refused although the rule was found"),
    (result(answer="yes"), "writer: a key fact is missing, and the checker let it through"),
    (WRONG, "writer: wrong yes or no, and the checker let it through"), (GOOD, ""),
])
def test_every_failure_has_a_reason(res, why):
    assert compare.judge(report({"A": res}), ITEMS)["A"]["reason"] == why


def test_unanswerable_and_ambiguous_questions_have_their_own_reasons():
    nothing = {**ITEM, "id": "A", "expected_chunk_ids": [], "required_facts": []}
    ask = {**nothing, "expected_status": "clarify", "clarify_about": "who"}
    reasons = [compare.judge(report({"A": r}), {"A": i})["A"]["reason"] for i, r in (
        (nothing, GOOD), (ask, GOOD), (ask, {**result("clarify"), "about": "where"}))]
    assert reasons == ["writer: answered something the rules do not cover", "writer: answered instead of asking",
                       "writer: asked for a detail, but the wrong one"]


def test_api_errors_are_not_regressions():
    c = compare.compare(report({"A": GOOD, "B": GOOD}), report({"A": result("error", error="api"), "B": GOOD}), ITEMS)
    assert (c["regressed"], c["not_compared"], c["compared"]) == ([], ["A"], 1)


def test_a_changed_label_is_applied_to_both_runs():
    strict = {"A": {**ITEMS["A"], "required_facts": ["WF", "limit"]}}
    c = compare.compare(report({"A": GOOD}), report({"A": GOOD}), strict)
    assert c["correct"]["old"] == c["correct"]["new"] == 0 and c["regressed"] == []


def test_a_changed_question_is_not_compared():
    assert compare.judge(report({"A": GOOD}), {"A": {**ITEMS["A"], "question": "Another?"}}) == {}


def test_luck():
    assert chance(5, 6) == 1 and chance(0, 0) == 1
    assert chance(8, 0) == pytest.approx(2 / 256) == pytest.approx(chance(0, 8))


def test_changed_settings_are_listed():
    c = compare.compare(report({"A": GOOD}, k=2), report({"A": GOOD}, k=5), ITEMS)
    assert c["settings_changed"] == {"k": [2, 5]} and "k: 2 -> 5" in describe(c)


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_info, "load", lambda name: (list(ITEMS.values()), "mark"))

    def write(name, data):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
        return str(tmp_path / name)
    return write


def test_reports_are_only_read_and_nothing_is_overwritten(files, tmp_path, capsys):
    old, new = files("old.json", report({"A": GOOD})), files("new.json", report({"A": WRONG}))
    before = [open(p, encoding="utf-8").read() for p in (old, new)]
    compare.main([old, new, "--save", str(tmp_path / "out.json")])
    assert "WORSE: 1" in capsys.readouterr().out
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["regressed"][0]["id"] == "A"
    with pytest.raises(SystemExit, match="Nothing was overwritten"):
        compare.main([old, new, "--save", old])
    assert before == [open(p, encoding="utf-8").read() for p in (old, new)]


@pytest.mark.parametrize("split", ["test", "test_v2"])
def test_sealed_labels_stay_closed(files, split, monkeypatch):
    path = files("sealed.json", report({"A": GOOD}, split=split))
    monkeypatch.setattr(datasets_info, "load", lambda name: pytest.fail("a sealed file was opened"))
    with pytest.raises(SystemExit, match="sealed"):
        compare.main([path, path])


def test_different_questions_or_other_files_are_refused(files):
    a, b = files("a.json", report({"A": GOOD}, split="dev")), files("b.json", report({"A": GOOD}))
    with pytest.raises(SystemExit, match="different questions"):
        compare.main([a, b])
    with pytest.raises(SystemExit, match="not a report"):
        compare.main([files("c.json", {"rows": [], "settings": {}}), b])


def agent_report(name, *steps, status="planned"):
    case = {"id": "P1", "message": "What if I get a B?", "expected_tools": ["calculate_repeat"],
            "expected_arguments": {"gpa": 2.4}, "expected_missing": []}
    row = {"case": case, "status": status, "error": "quota" if status == "error" else "", "steps": list(steps)}
    return case, {"agent": name, "model": "m", "rows": [row]}


def step(gpa, ok=True):
    return {"tool": "calculate_repeat", "arguments": {"gpa": gpa}, "ok": ok}


@pytest.mark.parametrize("steps,status,group", [
    ([step(2.4)], "planned", "still_correct"), ([step(3.4)], "planned", "regressed"),
    ([step(2.4, ok=False)], "refused", "regressed"), ([], "error", None),
])
def test_two_agents_are_compared_case_by_case(files, monkeypatch, steps, status, group):
    case, plain = agent_report("plain", step(2.4))
    _, chain = agent_report("langchain", *steps, status=status)
    old, new = compare.load(files("plain.json", plain)), compare.load(files("chain.json", chain))
    c = compare.compare(old, new, {"P1": case})
    assert [k for k in ("still_correct", "regressed", "improved", "still_failing") if c[k]] == ([group] if group else [])
    assert c["not_compared"] == ([] if group else ["P1"])
    assert c["settings_changed"] == {"agent": ["plain", "langchain"]}


def test_an_agent_and_a_question_run_cannot_be_compared(files):
    with pytest.raises(SystemExit, match="different questions"):
        compare.main([files("a.json", agent_report("plain")[1]), files("b.json", report({"A": GOOD}))])
