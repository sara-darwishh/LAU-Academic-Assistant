import json

import pytest

from lau_assistant import config
from lau_assistant.build_index import build_chunks, split_rules
from lau_assistant.retrieval import RetrievalError, Retriever


def test_source_files_still_produce_the_saved_chunks(chunks):
    assert build_chunks() == chunks


def test_source_file_without_a_year_is_rejected():
    with pytest.raises(ValueError, match="Academic Year"):
        split_rules("Section: A\nSubsection: B\nRule I.1 – Title\n\nText")


def test_a_second_source_file_does_not_change_existing_ids(tmp_path, chunks):
    first = next(config.SOURCES_DIR.glob("01_*.txt")).read_text(encoding="utf-8")
    (tmp_path / "01_a.txt").write_text(first, encoding="utf-8")
    (tmp_path / "02_b.txt").write_text(
        "Section: S\nSubsection: C\nRule C.1 – Load\n\nSome rule.\n\n"
        "Academic Year: 2025–2026\nOfficial source:\nhttps://example.org/x\n", encoding="utf-8")
    result = build_chunks(tmp_path)
    assert result[:5] == chunks[:5]
    assert result[5]["metadata"]["academic_year"] == "2025-2026"
    assert result[5]["metadata"]["source_url"] == "https://example.org/x"


def test_best_match_comes_first():
    chunks = [{"chunk_id": "a", "embedding": [1, 0]}, {"chunk_id": "b", "embedding": [0, 1]}]
    found = Retriever(encode=lambda text: [0.1, 0.9], chunks=chunks).retrieve("question", k=2)
    assert [c["chunk_id"] for _, c in found] == ["b", "a"]
    assert found[0][0] == pytest.approx(0.9)


@pytest.mark.parametrize("question,k", [("", 2), ("   ", 2), ("hello", 0)])
def test_bad_input_is_rejected(retriever, question, k):
    with pytest.raises(ValueError):
        retriever.retrieve(question, k)


def test_stale_embeddings_are_detected(tmp_path, monkeypatch, chunks):
    chunks[0]["text"] += " edited"
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(chunks), encoding="utf-8")
    monkeypatch.setattr(config, "CHUNKS_PATH", path)
    with pytest.raises(RetrievalError, match="out of date"):
        Retriever()


def test_missing_or_broken_files_say_what_to_run(tmp_path, monkeypatch):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    for path in (tmp_path / "missing.json", broken):
        monkeypatch.setattr(config, "EMBEDDINGS_PATH", path)
        with pytest.raises(RetrievalError, match="build_index"):
            Retriever()


def test_vectors_from_another_embedding_model_are_refused(monkeypatch):
    """bge-small also gives 384 numbers, so checking the size alone would miss this."""
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    with pytest.raises(RetrievalError, match="another embedding model"):
        Retriever()


def no_model(text):
    raise OSError("model could not be downloaded")


@pytest.mark.parametrize("encode", [no_model, lambda t: [1, 2, 3], lambda t: [float("nan")] * 384])
def test_embedding_problems_become_retrieval_errors(chunks, encode):
    from lau_assistant.retrieval import load_index
    with pytest.raises(RetrievalError):
        Retriever(encode=encode, chunks=load_index()).retrieve("question")


def test_no_rules_at_all():
    with pytest.raises(RetrievalError):
        Retriever(chunks=[])
