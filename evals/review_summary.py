"""Read a review sheet you filled in, and compare your judgement with the automatic score.

Run:  python -m evals.review_summary evals/results/rag_dev_....csv

If you and the automatic score often disagree, trust yourself and fix the scoring.
"""
import csv
import sys

from evals.metrics import show


def summarize(rows):
    def marks(name):
        column = next(c for c in rows[0] if c.startswith(name))
        return [(r, r[column].strip().lower()[:1]) for r in rows
                if r[column].strip().lower()[:1] in {"y", "n"}]
    lines = []
    for title, name in (("Correct", "HUMAN_correct"),
                        ("Quotes support the claims", "HUMAN_quotes"),
                        ("Answers the question", "HUMAN_answers")):
        given = marks(name)
        lines.append(show(f"{title} (human)", sum(m == "y" for _, m in given), len(given)))
    both = [(r["AUTO_score"] == "correct", m == "y") for r, m in marks("HUMAN_correct")
            if r["AUTO_score"] != "not_evaluated"]
    lines.append(show("Automatic score agrees with you", sum(a == b for a, b in both), len(both)))
    return "\n".join(lines)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1], newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    print(summarize(rows) if rows else "The sheet is empty.")


if __name__ == "__main__":
    main()
