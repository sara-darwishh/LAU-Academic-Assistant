"""What changed between two evaluation runs? Reads saved reports only: free, no key.

Run:  python -m evals.compare evals/results/OLD.json evals/results/NEW.json
      python -m evals.compare OLD.json NEW.json --all      also list every unchanged question
      python -m evals.compare OLD.json NEW.json --save evals/results/compare_x.json

It compares two reports from evals.run_rag, or two from evals.run_agent (for example the
plain agent and the LangChain agent).

Both runs are scored again with today's labels, so a changed label cannot look like a better
or worse assistant. Every changed question gets a reason. There is no pass or fail limit:
with small datasets a few questions change by chance, so a person must read the changes.
"""
import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

from evals import datasets_info
from evals.metrics import is_answerable, recall_at, score
from evals.run_agent import check

# From best to worst. A move up this list is an improvement, a move down a regression.
ORDER = ["correct", "incomplete", "missed_question", "false_refusal", "wrong_answer", "failed"]
SETTINGS = ["agent", "model", "writer", "verifier", "k", "second_chance", "embedding_model",
            "rules_fingerprint", "prompts_fingerprint", "dataset_fingerprint"]


def reason(item, result, outcome):
    """The first thing that went wrong, in the order in which the assistant works."""
    if outcome == "correct":
        return ""
    if outcome == "not_evaluated":
        return f"error: {result['error_type']}"
    found = [c["chunk_id"] for c in result["retrieved"]]
    if is_answerable(item) and recall_at(found, item["expected_chunk_ids"], len(found)) < (
            1 / len(item["expected_chunk_ids"]) if item.get("any_chunk") else 1):
        return "search: a needed rule was not found"
    if result["status"] == "blocked":
        return "checker: blocked by " + ", ".join(sorted({p["check"] for p in result["problems"]}))
    if result["status"] == "refused":
        return "writer: refused although the rule was found" if is_answerable(item) else "writer: refused instead of asking"
    if result["status"] == "clarify":
        return "writer: asked for a detail" + ("" if is_answerable(item) else ", but the wrong one")
    if outcome == "missed_question":
        return "writer: answered instead of asking"
    if outcome == "incomplete":
        return "writer: a key fact is missing, and the checker let it through"
    if not is_answerable(item):
        return "writer: answered something the rules do not cover"
    return "writer: wrong yes or no, and the checker let it through"


def load(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if {"agent", "model", "rows"} <= set(report):
        return {"settings": {"split": "agent_cases", "agent": report["agent"], "model": report["model"]},
                "rows": [{"item": {**r["case"], "question": r["case"]["message"]}, "agent": r} for r in report["rows"]]}
    if not {"settings", "rows"} <= set(report) or "split" not in report["settings"]:
        raise SystemExit(f"{path} is not a report from evals.run_rag or evals.run_agent.")
    return report


def judge_agent(item, row):
    """The agent has no text to score: the tools and their values must match exactly."""
    used = ", ".join(f"{s['tool']} {json.dumps(s['arguments'], sort_keys=True)}" for s in row["steps"] if s["ok"])
    if row["status"] == "error":
        return "not_evaluated", f"error: {row['error']}", used
    wrong = [name for name, ok in check(item, row["steps"]).items() if not ok]
    return ("failed", "agent: wrong " + ", ".join(wrong), used) if wrong else ("correct", "", used)


def judge(report, items):
    """{question ID: outcome and reason}, with today's labels for every question asked."""
    judged = {}
    for row in report["rows"]:
        item = items.get(row["item"]["id"])
        if item is not None and "agent" in row:
            item = {**item, "question": item["message"]}
        if item is None or item["question"] != row["item"]["question"]:
            continue  # the question itself changed: these two answers cannot be compared
        if "agent" in row:
            outcome, why, answer = judge_agent(item, row["agent"])
        else:
            outcome, answer = score(item, row["result"]), row["result"]["answer"]
            why = reason(item, row["result"], outcome)
        judged[item["id"]] = {"outcome": outcome, "reason": why, "answer": answer, "question": item["question"]}
    return judged


def chance(better, worse):
    """If changes were only luck, how often would they be at least this one-sided? (sign test)"""
    n = better + worse
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n)


def compare(old, new, items):
    a, b = judge(old, items), judge(new, items)
    both = [i for i in a if i in b]
    usable = [i for i in both if "not_evaluated" not in (a[i]["outcome"], b[i]["outcome"])]
    result = {"improved": [], "regressed": [], "still_correct": [], "still_failing": [], "other_reason": []}
    for i in usable:
        x, y = ORDER.index(a[i]["outcome"]), ORDER.index(b[i]["outcome"])
        change = {"id": i, "question": a[i]["question"],
                  "old": {k: a[i][k] for k in ("outcome", "reason", "answer")},
                  "new": {k: b[i][k] for k in ("outcome", "reason", "answer")}}
        if x != y:
            result["improved" if y < x else "regressed"].append(change)
        else:
            same = a[i]["reason"] == b[i]["reason"]
            result["still_correct" if not y else "still_failing" if same else "other_reason"].append(change)
    gained = sum(c["new"]["outcome"] == "correct" for c in result["improved"])
    lost = sum(c["old"]["outcome"] == "correct" for c in result["regressed"])
    return {**result, "compared": len(usable),
            "not_compared": sorted((set(a) | set(b)) - set(usable)),
            "correct": {"old": sum(a[i]["outcome"] == "correct" for i in usable),
                        "new": sum(b[i]["outcome"] == "correct" for i in usable),
                        "newly_correct": gained, "newly_not_correct": lost, "chance": round(chance(gained, lost), 3)},
            "reasons": {name: dict(Counter(run[i]["reason"] for i in usable if run[i]["reason"]).most_common())
                        for name, run in (("old", a), ("new", b))},
            "settings_changed": {k: [old["settings"].get(k), new["settings"].get(k)] for k in SETTINGS
                                 if old["settings"].get(k) != new["settings"].get(k)}}


def describe(c, everything=False):
    s = c["correct"]
    unchanged = {k: len(c[k]) for k in ("still_correct", "still_failing", "other_reason")}
    lines = [f"Compared {c['compared']} questions. Not compared (errors, or not in both): {c['not_compared'] or 'none'}",
             f"Correct: {s['old']} -> {s['new']}  ({s['newly_correct']} gained, {s['newly_not_correct']} lost)",
             f"Worse: {len(c['regressed'])}   Better: {len(c['improved'])}   "
             f"Unchanged: {sum(unchanged.values())} ({unchanged['still_correct']} correct in both runs, "
             f"{unchanged['still_failing'] + unchanged['other_reason']} failing in both)",
             f"If only luck were at work, a change this one-sided would happen in {s['chance']:.0%} of cases."]
    lines += ["", "WHAT WAS DIFFERENT"] + ([f"  {k}: {old} -> {new}" for k, (old, new) in c["settings_changed"].items()]
                                            or ["  No recorded setting. The code or the model's own variation."])
    for name, title in (("regressed", "WORSE"), ("improved", "BETTER"),
                        ("other_reason", "UNCHANGED, STILL FAILING FOR ANOTHER REASON"),
                        ("still_failing", "UNCHANGED, STILL FAILING"),
                        *([("still_correct", "UNCHANGED, STILL CORRECT")] if everything else [])):
        lines += ["", f"{title}: {len(c[name])}"]
        for x in c[name]:
            lines.append(f"  {x['id']:<5} {x['old']['outcome']} -> {x['new']['outcome']}: {x['question'][:80]}")
            lines += [f"        {when}: {x[when]['reason']}" for when in ("old", "new") if x[when]["reason"]]
    for when in ("old", "new"):
        lines += ["", f"WHY ANSWERS FAILED, {when.upper()} RUN"] + [f"  {n:>3}  {why}" for why, n in c["reasons"][when].items()]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--all", action="store_true", help="also list the questions that stayed correct")
    parser.add_argument("--save", type=Path, help="also write the full comparison as JSON")
    args = parser.parse_args(argv)
    old, new = load(args.old), load(args.new)
    splits = {r["settings"]["split"] for r in (old, new)}
    if len(splits) > 1:
        raise SystemExit(f"These runs used different questions ({' and '.join(sorted(splits))}), so they cannot be compared.")
    name = f"{splits.pop()}.json"
    if name in datasets_info.SEALED:
        raise SystemExit("A sealed test is run once, so there is nothing to compare. Its labels stay closed.")
    items, mark = datasets_info.load(name)
    result = compare(old, new, {i["id"]: i for i in items})
    print(describe(result, args.all))
    if args.save:
        if args.save.exists():
            raise SystemExit(f"\n{args.save} already exists. Nothing was overwritten.")
        args.save.write_text(json.dumps({"old": args.old, "new": args.new, "labels": mark, **result},
                                        indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
