import json
import random
import time

import pytest

from lau_assistant import config
from pipeline import benchmark
from pipeline import run as steps
from pipeline.run import clean, find_problem, process, run, split
from pipeline.store import Store

LONG = "A student may repeat a course when the final grade is below the required grade. "


def write(path, *documents):
    path.write_text("".join((d if isinstance(d, str) else json.dumps(d)) + "\n" for d in documents), encoding="utf-8")
    return path


def doc(name, text=LONG):
    return {"id": name, "text": text}


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "in.jsonl", tmp_path / "out.db"


def counts(report):
    return tuple(report[k] for k in ("new", "changed", "unchanged", "removed"))


# ------------------------------------------------------------------- clean, check, split

@pytest.mark.parametrize("raw,expected", [
    ("One\r\n\r\n\r\n  two   three ", "One\n\ntwo three"),
    ("<p>Fees &amp; aid</p><script>x < 1</script><p>B+</p>", "Fees & aid\n\nB+"),
    ("<nav>Home</nav><div>Text<br>more</div><footer>c</footer>", "Text\n\nmore"),
    ("GPA < 2.0 and > 1.5", "GPA < 2.0 and > 1.5"),          # not HTML: nothing may disappear
    ("e\u0301te\u0301 zero\u200bwidth\x00", "\u00e9t\u00e9 zerowidth"),
    ("<div><p>unclosed <b>tags", "unclosed tags"), ("", ""),
])
def test_cleaning_keeps_the_words_and_drops_the_rest(raw, expected):
    assert clean(raw) == expected and clean(clean(raw)) == clean(raw)


def test_a_broken_page_with_many_open_tags_is_read_in_a_reasonable_time():
    """The time once grew with the square of the length. Now this takes well under a second."""
    start = time.perf_counter()
    assert clean("<p " * 200_000).startswith("<p <p")  # no tag is closed, so nothing is HTML
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize("text,problem", [
    ("short", "too short"), ("x" * (steps.MAX_CHARS + 1), "too long"), ("1234567890 !@#$% " * 9, "too few letters"),
])
def test_problems_have_a_reason(text, problem):
    assert problem in find_problem(text)


def test_real_rules_with_many_numbers_are_accepted():
    for path in config.SOURCES_DIR.glob("*.txt"):
        assert find_problem(clean(path.read_text(encoding="utf-8"))) is None, path.name


def test_splitting_loses_no_word_and_respects_the_size():
    rng = random.Random(1)
    for _ in range(200):
        text = clean("\n\n".join("w" * rng.randint(1, 2500) if rng.random() < 0.1 else
                                 " ".join("word" * rng.randint(1, 3) for _ in range(rng.randint(1, 300)))
                                 for _ in range(rng.randint(1, 8))))
        chunks = split(text)
        assert all(0 < len(c) <= steps.CHUNK_CHARS for c in chunks)
        assert "".join("".join(chunks).split()) == "".join(text.split())


# --------------------------------------------------------------------------- whole runs

def test_only_new_and_changed_documents_are_processed(paths, monkeypatch):
    source, db = paths
    assert counts(run(write(source, doc("a"), doc("b", LONG + "B"), doc("c", LONG + "C")), db)) == (3, 0, 0, 0)
    done = []
    monkeypatch.setattr(steps, "process", lambda d: done.append(d[0]) or process(d))
    report = run(write(source, doc("a"), doc("b", LONG + "new"), doc("d", LONG + "D")), db)
    assert counts(report) == (1, 1, 1, 1) and done == ["b", "d"]
    assert report["totals"]["documents"] == 3 and report["totals"]["chunks"] == 3


def test_duplicates_share_one_text_and_survive_each_other(paths):
    source, db = paths
    report = run(write(source, doc("a"), doc("b", f"<p>{LONG}</p>"), doc("c", LONG + "C")), db)
    assert (report["totals"]["duplicates"], report["totals"]["chunks"]) == (1, 2)
    report = run(write(source, doc("b", f"<p>{LONG}</p>")), db)  # the first copy is gone
    assert report["totals"] == {"documents": 1, "good": 1, "different_texts": 1, "duplicates": 0, "chunks": 1, "problems": {}}


def test_bad_lines_are_kept_with_a_reason_and_do_not_stop_the_run(paths):
    source, db = paths
    write(source, doc("a"), "{broken", '{"id": "x"}', '["a list"]', '{"id": 5, "text": "t"}', "", doc("a", LONG + "again"), doc("z", "no"))
    with source.open("ab") as file:
        file.write(b'{"id": "latin", "text": "caf\xe9"}\n')
    first = run(source, db)
    assert first["totals"]["good"] == 1 and first["repeated_ids"] == 1
    assert first["totals"]["problems"] == {"not a valid line: id and text are needed": 5, "the same id was used twice": 1,
                                           "too short: under 50 characters": 1}
    again = run(source, db)
    assert again["unchanged"] == again["read"] == 8 and again["fingerprint"] == first["fingerprint"]


def test_a_stopped_run_continues_and_ends_with_the_same_result(paths, tmp_path, monkeypatch):
    source, db = paths
    write(source, *[doc(f"d{n}", LONG * (1 + n % 7) + str(n % 40)) for n in range(100)])
    whole = run(source, tmp_path / "whole.db", batch_size=10)
    save, calls = Store.save, []

    def crash(self, *batch):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        save(self, *batch)
    monkeypatch.setattr(Store, "save", crash)
    with pytest.raises(KeyboardInterrupt):
        run(source, db, batch_size=10)
    monkeypatch.setattr(Store, "save", save)
    report = run(source, db, batch_size=10)
    assert counts(report) == (70, 0, 30, 0) and report["fingerprint"] == whole["fingerprint"]


def test_a_batch_is_saved_completely_or_not_at_all(paths):
    source, db = paths
    store = Store(db, source)
    with pytest.raises(Exception):
        store.save([], [("a", "h", "t", None, ["text"]), ("b", "h", "t2", None, [object()])])
    assert store.totals()["documents"] == store.totals()["chunks"] == 0
    store.close()


def test_a_stopped_run_never_deletes_what_it_did_not_reach(paths, monkeypatch):
    source, db = paths
    run(write(source, doc("a"), doc("b", LONG + "B")), db, batch_size=1)
    monkeypatch.setattr(steps, "process", lambda d: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(write(source, doc("new", LONG + "N"), doc("b", LONG + "B")), db, batch_size=1)
    store = Store(db, source)
    assert store.totals()["documents"] == 2
    store.close()


def test_several_processes_give_the_same_result(paths, tmp_path):
    source, db = paths
    benchmark.make_documents(source, 300)
    assert run(source, db, workers=2)["fingerprint"] == run(source, tmp_path / "one.db")["fingerprint"]


def test_an_empty_or_different_input_deletes_nothing(paths, tmp_path):
    source, db = paths
    run(write(source, doc("a")), db)
    with pytest.raises(SystemExit, match="another input"):
        run(write(tmp_path / "other.jsonl", doc("x")), db)
    with pytest.raises(SystemExit, match="nothing was changed"):
        run(write(source), db)
    with pytest.raises(SystemExit, match="does not exist"):
        run(tmp_path / "missing", db)
    assert run(write(source, doc("a")), db)["unchanged"] == 1


def test_a_folder_with_different_files(tmp_path):
    folder = tmp_path / "docs"
    (folder / "deep").mkdir(parents=True)
    (folder / "a.txt").write_text(LONG, encoding="utf-8")
    (folder / "deep" / "b.HTML").write_text(f"<p>{LONG}</p>", encoding="utf-8")
    (folder / "c.md").write_bytes("caf\u00e9 ".encode("latin-1") * 30)
    (folder / "picture.png").write_bytes(b"\x89PNG")
    report = run(folder, tmp_path / "x.db")
    assert report["read"] == 3 and report["totals"]["duplicates"] == 1
    assert report["totals"]["problems"] == {"not UTF-8 text": 1}


def test_the_checked_rules_are_only_read(tmp_path):
    files = [p for p in config.CHUNKS_PATH.parent.rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in files}
    report = run(config.SOURCES_DIR, tmp_path / "rules.db")
    assert report["totals"]["good"] == 14 and not report["totals"]["problems"]
    assert before == {p: p.read_bytes() for p in files}


# --------------------------------------------------------------------------- benchmark

def test_the_benchmark_passes_its_own_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    benchmark.main(["--documents", "4000", "--workers", "1"])
    report = json.loads(next(tmp_path.glob("pipeline_benchmark_*.json")).read_text(encoding="utf-8"))
    assert report["generated_documents"] is True and all(report["checks"].values())
    assert all(r["peak_memory_mb"] > 5 for r in report["runs"].values())
    assert "WRONG" not in capsys.readouterr().out


def test_the_benchmark_would_notice_a_missed_duplicate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    make = benchmark.make_documents
    monkeypatch.setattr(benchmark, "make_documents",
                        lambda *a, **k: {**(p := make(*a, **k)), "duplicates": p["duplicates"] + 1})
    with pytest.raises(SystemExit):
        benchmark.main(["--documents", "2000", "--workers", "1"])
    assert "WRONG  every planted duplicate" in capsys.readouterr().out


@pytest.mark.parametrize("busy_times,said", [(0, ""), (2, ""), (99, "Could not delete")])
def test_a_file_that_is_still_open_does_not_stop_the_benchmark(busy_times, said, monkeypatch, capsys):
    """Seen on Windows: the results were ready, but a temporary file could not be deleted yet."""
    delete, attempts = benchmark.shutil.rmtree, []

    def busy(folder, ignore_errors):
        attempts.append(folder)
        if len(attempts) > busy_times:
            delete(folder, ignore_errors=ignore_errors)
    monkeypatch.setattr(benchmark.shutil, "rmtree", busy)
    with benchmark.temporary_folder(tries=4, wait=0) as folder:
        (folder / "stopped.db").write_text("x")
    shown = capsys.readouterr().out
    assert (said in shown) if said else shown == ""
    assert folder.exists() == bool(said) and len(attempts) == min(busy_times + 1, 4)
    if folder.exists():
        delete(folder)
