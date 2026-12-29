"""The terminal version: one question, one mistake, then goodbye. No model and no key."""
import ask
from conftest import GOOD, fake_llm, verified
from lau_assistant.pipeline import Assistant

WF = {"text": "A WF counts as a repeat.", "evidence_id": "chunk_1", "quote": "A WF in a course counts as a repeat."}


def test_a_whole_conversation(retriever, monkeypatch, capsys):
    app = Assistant(retriever, fake_llm({"status": "answered", "verdict": "yes", "claims": [WF]}),
                    fake_llm(verified(GOOD, verdict="correct")), log_path=None)
    typed = iter(["Does a WF count?", "   ", "exit"])
    monkeypatch.setattr(ask, "Assistant", lambda: app)
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    ask.main()
    shown = capsys.readouterr().out
    assert "[answered] Yes. A WF counts as a repeat." in shown and WF["quote"] in shown
    assert "https://catalog.lau.edu.lb/" in shown and "Please enter a question." in shown
