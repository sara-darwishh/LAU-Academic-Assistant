"""Does search find the right rule? No LLM calls, so it is free.

Run:  python -m evals.run_retrieval
      python -m evals.run_retrieval --method hybrid
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from evals import datasets_info
from evals.metrics import is_answerable, recall_at, reciprocal_rank
from lau_assistant import config
from lau_assistant.retrieval import RetrievalError, Retriever

RESULTS = Path(__file__).parent / "results"


def keyword_ranking(question, chunks):
    def words(text):
        return set(re.findall(r"\b[\w-]+\b", text.lower()))
    asked = words(question)
    scored = [(len(asked & words(c["text"])) / max(1, len(asked)), c["chunk_id"]) for c in chunks]
    return sorted(scored, key=lambda pair: -pair[0])


def rank(method, retriever, question):
    everything = len(retriever.chunks)
    semantic = [(s, c["chunk_id"]) for s, c in retriever.retrieve(question, everything)]
    if method == "semantic":
        return [i for _, i in semantic]
    keyword = keyword_ranking(question, retriever.chunks)
    if method == "keyword":
        return [i for _, i in keyword]
    if method == "hybrid":
        words = {i: s for s, i in keyword}
        combined = {i: 0.7 * s + 0.3 * words[i] for s, i in semantic}
    else:  # rrf: add up 1 / (60 + position) from both lists
        combined = {i: 0.0 for _, i in semantic}
        for ranking in (semantic, keyword):
            for position, (_, i) in enumerate(ranking, start=1):
                combined[i] += 1 / (60 + position)
    return sorted(combined, key=lambda i: -combined[i])


def measure(rankings):
    """rankings: a list of (expected rule IDs, ranked rule IDs)."""
    n = len(rankings)
    return {**{f"recall@{k}": sum(recall_at(r, e, k) for e, r in rankings) / n for k in (1, 2, 3)},
            "mrr": sum(reciprocal_rank(r, e) for e, r in rankings) / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="semantic",
                        choices=["semantic", "keyword", "hybrid", "rrf"])
    parser.add_argument("--origin", default="", help="only questions from this original file")
    args = parser.parse_args()

    dataset, mark = datasets_info.load("dev.json")
    items = [i for i in dataset if is_answerable(i) and args.origin in i["origin"]]
    if not items:
        raise SystemExit("No questions match.")
    try:
        retriever = Retriever()
        ranked = [rank(args.method, retriever, i["question"]) for i in items]
    except RetrievalError as error:
        raise SystemExit(f"Search failed: {error}")
    ids = [c["chunk_id"] for c in retriever.chunks]
    expected = [i["expected_chunk_ids"] for i in items]
    scores = measure(list(zip(expected, ranked)))
    # A "search" that ignores the question and always lists the rules in the same order.
    ignoring = measure([(e, ids) for e in expected])

    print(f"\nMethod: {args.method} | {len(items)} development questions | {len(ids)} rules")
    print(f"{'':<10}{'this method':>12}{'ignoring the question':>24}")
    for name, value in scores.items():
        print(f"{name:<10}{value:>12.1%}{ignoring[name]:>24.1%}")
    failures = [{"id": i["id"], "question": i["question"], "expected": i["expected_chunk_ids"],
                 "top_2": r[:2]} for i, r in zip(items, ranked)
                if recall_at(r, i["expected_chunk_ids"], 2) < 1]
    print(f"\nA needed rule was missing from the top 2: {len(failures)} question(s)")
    for f in failures:
        print(f"  {f['id']}: {f['question']}  expected {f['expected']}, got {f['top_2']}")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"retrieval_{args.method}_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({
        "method": args.method, "origin": args.origin, "embedding_model": config.EMBEDDING_MODEL,
        "dataset_fingerprint": mark, "questions": len(items), "scores": scores,
        "ignoring_the_question": ignoring, "failures": failures},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
