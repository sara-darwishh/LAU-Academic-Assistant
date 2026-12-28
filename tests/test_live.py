"""Integration tests with the real embedding model and the real LLM.

They cost API requests, so plain `pytest` skips them. Run:  pytest -m live
"""
import pytest

from lau_assistant import config
from lau_assistant.pipeline import Assistant
from lau_assistant.retrieval import Retriever

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def assistant():
    if not config.has_llm_settings():
        pytest.skip("no API key in .env")
    return Assistant(log_path=None)


def test_real_search_repeats_the_recorded_scores():
    """Needs the embedding model but no API key."""
    import json
    from evals import datasets_info
    from evals.run_retrieval import measure
    items = [i for i in json.loads(datasets_info.read("dev.json"))
             if i["origin"] == "retrieval_evaluation.json"]
    search = Retriever().only({config.REPEATS})
    scores = measure([(i["expected_chunk_ids"],
                       [c["chunk_id"] for _, c in search.retrieve(i["question"], 5)]) for i in items])
    assert scores["recall@1"] == pytest.approx(0.8) and scores["recall@2"] == 1


@pytest.mark.parametrize("question,allowed", [
    ("Does a WF count as a repeat?", {"answered"}),
    ("How much does a dorm room cost?", {"refused", "blocked"}),
])
def test_real_answers(assistant, question, allowed):
    result = assistant.answer(question)
    if result.error_type == "api":
        pytest.skip(f"the API was not available: {result.error}")
    assert result.status in allowed, result
