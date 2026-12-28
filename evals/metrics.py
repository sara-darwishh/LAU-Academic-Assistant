"""Scoring in plain Python: same answers in, same scores out. No LLM involved."""
import re


def recall_at(retrieved, expected, k):
    return len(set(retrieved[:k]) & set(expected)) / len(expected)


def reciprocal_rank(retrieved, expected):
    return next((1 / rank for rank, chunk_id in enumerate(retrieved, start=1)
                 if chunk_id in expected), 0.0)


def is_answerable(item):
    return bool(item["expected_chunk_ids"])


def completeness(item, answer):
    """(key facts found, key facts needed). Looks for words, so check misses by hand."""
    needed = item["required_facts"]
    return sum(bool(re.search(p, answer, re.IGNORECASE)) for p in needed), len(needed)


def score(item, result):
    """Judge one question.

    correct        right verdict and all key facts, or a rightful "I don't know"
    incomplete     right verdict, but a key fact was not found in the answer
    wrong_answer   wrong verdict, or an answer the rules do not contain: the expensive mistake
    false_refusal  no answer although the rules contain it: the cheaper mistake
    not_evaluated  the API failed, so we learned nothing
    missed_question  the question was ambiguous, but the assistant answered without asking

    An item with expected_status "clarify" is ambiguous on purpose. also_accept lists other
    verdicts that are fair, for example "info" for a yes that depends on conditions.
    """
    if result["status"] == "error":
        return "not_evaluated"
    answered = result["status"] == "answered"
    if item.get("expected_status") == "clarify":
        if result["status"] == "clarify":
            return "correct" if result.get("about") == item["clarify_about"] else "incomplete"
        return "missed_question" if answered else "false_refusal"
    if not is_answerable(item):
        return "wrong_answer" if answered else "correct"
    if not answered:
        return "false_refusal"
    if result["verdict"] not in {item["expected_verdict"], *item.get("also_accept", [])}:
        return "wrong_answer"
    found, needed = completeness(item, result["answer"])
    return "correct" if found == needed else "incomplete"


def citation_counts(item, result):
    """(right citations, all citations, expected citations) for one answer."""
    cited = {s["chunk_id"] for s in result["sources"]}
    expected = set(item["expected_chunk_ids"])
    if item.get("any_chunk") and cited & expected:  # either rule is enough proof
        expected = cited & expected
    return len(cited & expected), len(cited), len(expected)


def interval(successes, total):
    """95% Wilson interval: the range the true rate plausibly lies in."""
    if not total:
        return None
    z, p = 1.96, successes / total
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / (1 + z * z / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def show(label, successes, total):
    if not total:
        return f"{label:<34} n/a"
    low, high = interval(successes, total)
    return (f"{label:<34} {successes}/{total} = {successes / total:.1%}  "
            f"(95% range {low:.0%} to {high:.0%})")


def divide(top, bottom):
    return top / bottom if bottom else None


def confusion(pairs):
    """pairs: (should_reject, was_rejected).

    POSITIVE = a bad answer that should be rejected. NEGATIVE = a good answer.
    TP bad and rejected        FP good but rejected (annoying)
    FN bad but let through     TN good and accepted
       (dangerous)
    """
    tp = sum(bad and hit for bad, hit in pairs)
    fn = sum(bad and not hit for bad, hit in pairs)
    fp = sum(not bad and hit for bad, hit in pairs)
    tn = sum(not bad and not hit for bad, hit in pairs)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": divide(tp + tn, len(pairs)),
            "precision": divide(tp, tp + fp),   # of the rejected ones, how many were bad
            "recall": divide(tp, tp + fn),      # of the bad ones, how many were rejected
            "f1": divide(2 * tp, 2 * tp + fp + fn)}
