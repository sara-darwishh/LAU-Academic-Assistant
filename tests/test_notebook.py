"""Runs every cell of the notebook with the internet blocked. Needs LangChain, but not Jupyter."""
import json
import socket

import pytest

pytest.importorskip("langchain")
from experiments import langchain_agent  # noqa: E402
from lau_assistant import config  # noqa: E402

FOLDER = config.ROOT / "experiments"
CELLS = [c for c in json.loads((FOLDER / "plain_vs_langchain.ipynb").read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]
SOURCES = ["".join(c["source"]) for c in CELLS]


@pytest.fixture
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("the notebook tried to use the internet or a real model")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(langchain_agent, "make_model", blocked)
    monkeypatch.chdir(FOLDER)


def test_every_cell_runs_without_internet(offline, capsys):
    names = {}
    for source in SOURCES:
        exec(source, names)
    shown = capsys.readouterr().out
    assert "Same plan for 12 of 12" in shown
    assert "  DIFFERENT" not in shown and ": DIFFERENT" not in shown
    assert "Worse: 0   Better: 6   Unchanged: 63" in shown
    assert "Worse: 1   Better: 0   Unchanged: 11" in shown
    assert "Same numbers given to the calculator: True" in shown
    assert "35 requests by its own count, 36 really sent (limit 60), 22834 tokens" in shown


def test_the_saved_outputs_come_from_the_saved_reports():
    """What a visitor sees on GitHub must be the measured numbers."""
    shown = json.dumps([c["outputs"] for c in CELLS])
    for name in ("agent_plain_20261228-171826", "agent_langchain_20261228-202303"):
        report = json.loads((config.ROOT / "evals" / "results" / f"{name}.json").read_text(encoding="utf-8"))
        correct = sum(all(r["checks"].values()) for r in report["rows"])
        assert f"{correct}/{len(report['rows'])} =" in shown
        assert all(json.dumps(line)[1:-1] in shown for line in report["summary"])
