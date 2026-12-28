"""Evaluate the real assistant end to end. Usually 2 LLM calls per question.

Run:  python -m evals.run_rag                 development questions
      python -m evals.run_rag --limit 5       a quick try
      python -m evals.run_rag --split dev_v2 --no-correction    without the one second chance
      python -m evals.run_rag --k 5           baseline: give the model every rule
      python -m evals.run_rag --split dev_v2  development questions on all topics
      python -m evals.run_rag --split test --final    a sealed test, once, at the end

dev and test run against the five repetition rules, as they always did. dev_v2 and test_v2
run against all rules. So the scores of the two generations must not be compared directly.

Replies are cached in evals/.cache, so an interrupted run continues for free.
"""
import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import median

from evals import datasets_info
from evals.metrics import (citation_counts, completeness, is_answerable, recall_at,
                           reciprocal_rank, score, show)
from lau_assistant import config, generation, grounding
from lau_assistant.llm import LLM, RateLimiter
from lau_assistant.pipeline import Assistant

FOLDER = Path(__file__).parent
STOP_AFTER_ERRORS = 3
REVIEW_COLUMNS = [
    "id", "category", "question", "expected_answer",
    "AUTO_status", "AUTO_score", "AUTO_failed_checks",
    "assistant_answer", "claims_and_quotes",
    "HUMAN_correct (y/n)", "HUMAN_quotes_support_claims (y/n)",
    "HUMAN_answers_the_question (y/n)", "HUMAN_notes"]


def evaluate(assistant, items):
    rows, errors_in_a_row = [], 0
    for number, item in enumerate(items, start=1):
        result = asdict(assistant.answer(item["question"]))
        outcome = score(item, result)
        rows.append({"item": item, "result": result, "outcome": outcome})
        print(f"{number}/{len(items)} {item['id']:<4} {outcome:<14} "
              f"[{result['status']}] {item['question'][:70]}")
        if outcome != "not_evaluated":
            errors_in_a_row = 0
            continue
        print(f"    {result['error_type']}: {result['error'][:150]}")
        errors_in_a_row += 1
        if errors_in_a_row == STOP_AFTER_ERRORS:
            print(f"\nStopped after {STOP_AFTER_ERRORS} errors in a row, to save your quota. "
                  "Good replies are cached: run the same command later to continue.")
            break
    return rows


def summarize(rows, planned=None):
    planned = planned or len(rows)
    done = [r for r in rows if r["outcome"] != "not_evaluated"]
    failed = Counter(r["result"]["error_type"] for r in rows if r["outcome"] == "not_evaluated")
    ambiguous = [r for r in done if r["item"].get("expected_status") == "clarify"]
    can = [r for r in done if is_answerable(r["item"])]
    cannot = [r for r in done if not is_answerable(r["item"]) and r not in ambiguous]
    answered = [r for r in can if r["result"]["status"] == "answered"]
    blocked = [r for r in done if r["result"]["status"] == "blocked"]
    count = Counter(r["outcome"] for r in done)

    lines = [f"Evaluated {len(done)} of {planned} questions",
             f"Errors (not counted as wrong): {dict(failed) or 0} | not reached: {planned - len(rows)}",
             "", "ANSWERS",
             show("Correct overall", count["correct"], len(done)),
             show("Wrong answers (expensive)", count["wrong_answer"], len(done)),
             show("Incomplete answers", sum(r["outcome"] == "incomplete" for r in can), len(can)),
             show("False refusals (cheaper)", sum(r["outcome"] == "false_refusal" for r in can), len(can)),
             show("Correctly declined", sum(r["outcome"] == "correct" for r in cannot), len(cannot))]
    if ambiguous:
        lines.append(show("Asked the right question back", sum(r["outcome"] == "correct" for r in ambiguous),
                          len(ambiguous)))
        lines.append(show("Asked back without need", sum(r["result"]["status"] == "clarify" for r in done
                                                         if r not in ambiguous), len(done) - len(ambiguous)))
    for category in dict.fromkeys(r["item"]["category"] for r in done):
        part = [r for r in done if r["item"]["category"] == category]
        lines.append(show(f"  {category}", sum(r["outcome"] == "correct" for r in part), len(part)))
    for topic in dict.fromkeys(r["item"]["topic"] for r in done if "topic" in r["item"]):
        part = [r for r in done if r["item"]["topic"] == topic]
        lines.append(show(f"  topic: {topic}", sum(r["outcome"] == "correct" for r in part), len(part)))
    facts = [completeness(r["item"], r["result"]["answer"]) for r in answered]
    lines.append(show("Key facts found in answers", sum(f for f, _ in facts), sum(n for _, n in facts)))

    lines += ["", "GROUNDING (the assistant's own checker, not an independent judge)",
              show("Answers blocked", len(blocked), len(done))]
    checks = Counter(c for r in blocked for c in {p["check"] for p in r["result"]["problems"]})
    lines += [f"  blocked by {name}: {n}" for name, n in checks.most_common()]
    lines += correction_lines(rows)
    lines.append("Faithfulness and relevance: fill in the review sheet, then run evals.review_summary")

    lines += ["", "CITATIONS"]
    right, cited, expected = (sum(x) for x in zip(
        *[citation_counts(r["item"], r["result"]) for r in answered])) if answered else (0, 0, 0)
    lines += [show("Citation precision", right, cited), show("Citation recall", right, expected)]

    if can:
        ranked = [([c["chunk_id"] for c in r["result"]["retrieved"]], r["item"]["expected_chunk_ids"])
                  for r in can]
        k = len(ranked[0][0])
        lines += ["", "RETRIEVAL"]
        for name, values in ((f"Recall@{n}", [recall_at(ids, e, n) for ids, e in ranked])
                             for n in dict.fromkeys((1, k))):
            lines.append(f"{name:<34} {sum(values) / len(can):.1%}")
        lines.append(f"{f'MRR@{k}':<34} {sum(reciprocal_rank(*r) for r in ranked) / len(can):.3f}")

    lines += ["", "ENGINEERING"]
    lines.append(show("Error rate", sum(failed.values()), len(rows)))
    results = [r["result"] for r in rows]
    lines.append(f"New API requests: {sum(r['calls'] for r in results)} | "
                 f"retries: {sum(r['retries'] for r in results)} | "
                 f"cached replies: {sum(r['cached_calls'] for r in results)}")
    live = [r["result"] for r in done if not r["result"]["cached_calls"]]
    if live:
        times = sorted(r["latency_s"] - r["waited_s"] for r in live)
        lines.append(f"Latency without rate-limit waits: median {median(times):.1f}s, "
                     f"slowest {times[-1]:.1f}s ({len(live)} uncached questions)")
        lines.append(f"Tokens per question: {sum(r['input_tokens'] for r in live) / len(live):.0f} in, "
                     f"{sum(r['output_tokens'] for r in live) / len(live):.0f} out")
        if live[0]["cost_usd"] is None:
            lines.append("Cost: unknown (needs prices in .env, and one model for both steps)")
        else:
            lines.append(f"Estimated cost per 1,000 questions: "
                         f"${1000 * sum(r['cost_usd'] for r in live) / len(live):.2f}")
    return "\n".join(lines)


def correction_lines(rows):
    """What the one second chance achieved, and what it cost."""
    tried = [(r, r["result"]["correction"]) for r in rows if r["result"].get("correction")]
    if not tried:
        return []
    passed = [r for r, c in tried if c["outcome"] == "passed"]
    total = {k: sum(c[k] for _, c in tried) for k in
             ("calls", "retries", "input_tokens", "output_tokens", "latency_s", "waited_s")}
    costs = [c["cost_usd"] for _, c in tried]
    lines = ["", "SECOND CHANCE (one correction, then all checks again)",
             show("Blocked answers that were corrected", len(passed), len(tried)),
             show("Corrected answers scored correct", sum(r["outcome"] == "correct" for r in passed), len(passed))]
    lines += [f"  {outcome}: {n}" for outcome, n in Counter(c["outcome"] for _, c in tried).most_common()]
    lines.append(f"Extra: {total['calls']} requests ({total['retries']} retries), {total['input_tokens']} tokens in, "
                 f"{total['output_tokens']} out, {total['latency_s'] - total['waited_s']:.1f}s without waits, cost "
                 + (f"${sum(costs):.4f}" if None not in costs else "unknown"))
    return lines + [""]


def cell(text):
    """Excel runs cells that start with these signs as formulas. A quote mark stops that."""
    text = str(text)
    return "'" + text if text[:1] in tuple("=+-@") and text else text


def write_review_sheet(path, rows):
    """AUTO_ columns come from code. HUMAN_ columns are yours, and count as the truth."""
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(REVIEW_COLUMNS)
        for r in rows:
            item, result = r["item"], r["result"]
            claims = "\n".join(f'{n}. {c["text"]}  [{c["evidence_id"]}: "{c["quote"]}"]'
                               for n, c in enumerate(result["claims"], start=1))
            checks = ", ".join(sorted({p["check"] for p in result["problems"]}))
            writer.writerow([cell(v) for v in (
                item["id"], item["category"], item["question"], item["expected_answer"],
                result["status"], r["outcome"], checks, result["answer"], claims)] + [""] * 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "dev_v2", "test_v2"], default="dev")
    parser.add_argument("--final", action="store_true", help="needed for a sealed test set")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--no-correction", action="store_true", help="for a comparison without the second chance")
    args = parser.parse_args()
    results = FOLDER / "results"
    name = f"{args.split}.json"
    if name in datasets_info.SEALED:
        if not args.final:
            raise SystemExit("The test set is sealed. If you look at it and then change the "
                             "system, it stops being a fair test. When everything is finished: "
                             f"--split {args.split} --final")
        if args.limit or args.k or args.no_correction:
            raise SystemExit("The final test runs once, complete, with the normal settings.")
        earlier = len(list(results.glob(f"rag_{args.split}_[0-9]*.json")))
        if earlier:
            print(f"WARNING: the test set was already run {earlier} time(s). Report the FIRST "
                  "complete result. This is only fair if you are finishing an interrupted run.")

    items, mark = datasets_info.load(name)
    items = items[:args.limit]
    limiter, cache = RateLimiter(config.LLM_RPM), FOLDER / ".cache"
    try:
        assistant = Assistant(
            writer=LLM(config.LLM_MODEL, limiter=limiter, cache_dir=cache, max_attempts=5),
            verifier=LLM(config.VERIFIER_MODEL, limiter=limiter, cache_dir=cache, max_attempts=5),
            k=args.k, log_path=None, topics=datasets_info.TOPICS.get(name),
            second_chance=not args.no_correction)
    except RuntimeError as error:
        raise SystemExit(str(error))
    rows = evaluate(assistant, items)
    summary = summarize(rows, len(items))
    print(f"\n===== {args.split.upper()} RESULTS =====\n{summary}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results.mkdir(exist_ok=True)
    report = {
        "settings": {
            "split": args.split, "limit": args.limit, "k": assistant.rules_shown(), "time": stamp,
            "writer": config.LLM_MODEL, "verifier": config.VERIFIER_MODEL,
            "independent_verifier": config.LLM_MODEL != config.VERIFIER_MODEL,
            "second_chance": assistant.second_chance and name not in datasets_info.TOPICS,
            "embedding_model": config.EMBEDDING_MODEL, "dataset_fingerprint": mark,
            "rules_fingerprint": datasets_info.fingerprint(
                config.CHUNKS_PATH.read_text(encoding="utf-8")),
            "prompts_fingerprint": datasets_info.fingerprint(
                generation.SYSTEM_PROMPT + ("" if name in datasets_info.TOPICS
                                            else generation.SEVERAL_TOPICS + generation.CORRECTION)
                + grounding.VERIFIER_PROMPT)},
        "summary": summary.splitlines(), "rows": rows}
    path = results / f"rag_{args.split}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_review_sheet(path.with_suffix(".csv"), rows)
    print(f"\nSaved {path.name} and a review sheet: {path.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
