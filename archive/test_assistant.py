
import pytest

from evidence_validator import validate_evidence_ids


# Sample evidence returned by retrieval
retrieved_chunks = [
    {"chunk_id": "chunk_1"},
    {"chunk_id": "chunk_3"}
]


def test_accepts_valid_evidence_id():
    result = validate_evidence_ids(
        ["chunk_1"],
        retrieved_chunks
    )

    assert result == ["chunk_1"]


def test_accepts_multiple_valid_evidence_ids():
    result = validate_evidence_ids(
        ["chunk_1", "chunk_3"],
        retrieved_chunks
    )

    assert result == ["chunk_1", "chunk_3"]


def test_rejects_unknown_evidence_id():
    with pytest.raises(ValueError):
        validate_evidence_ids(
            ["chunk_9"],
            retrieved_chunks
        )


def test_rejects_non_string_evidence_id():
    with pytest.raises(ValueError):
        validate_evidence_ids(
            [123],
            retrieved_chunks
        )


def test_removes_duplicate_evidence_ids():
    result = validate_evidence_ids(
        ["chunk_1", "chunk_1"],
        retrieved_chunks
    )

    assert result == ["chunk_1"]


def test_accepts_empty_evidence_list():
    result = validate_evidence_ids(
        [],
        retrieved_chunks
    )

    assert result == []


def test_rejects_non_list_evidence_ids():
    with pytest.raises(ValueError):
        validate_evidence_ids(
            "chunk_1",
            retrieved_chunks
        )
