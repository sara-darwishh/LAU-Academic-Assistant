"""Judge the assistant's answers yourself, one at a time, in the terminal.

Run:   python -m evals.review evals/results/rag_dev_v2_....csv
Then:  python -m evals.review_summary evals/results/rag_dev_v2_....csv

You see every answer the automatic score did not call correct, every answer that needed the
second chance, and a random sample of the others. The expected label is not shown, so it cannot influence you.
Press r to read the rules the assistant found, together with any rule it needed but missed,
without a mark saying which is which. Every reply is saved at once: stop with q and run the
same command to continue.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

from lau_assistant import config

SAMPLE = 20
FIRST, OTHERS = "HUMAN_correct", ("HUMAN_quotes", "HUMAN_answers")
NO_ANSWER = {"refused": "The assistant said it could not find this. Was that right?",
             "blocked": "An answer was written but blocked. Was it right not to show it?",
             "clarify": "The assistant asked for a missing detail. Was it right to ask?"}


def choose(rows, sample=SAMPLE, corrected=()):
    """Always the same questions for the same file, so a stopped review can continue."""
    judged = [r for r in rows if r["AUTO_score"] != "not_evaluated"]
    doubtful = [r["id"] for r in judged if r["AUTO_score"] != "correct"]
    second = [r["id"] for r in judged if r["id"] in corrected and r["id"] not in doubtful]
    others = [r["id"] for r in judged if r["id"] not in {*doubtful, *second}]
    return doubtful + second + random.Random(0).sample(others, min(sample, len(others)))


def column(row, start):
    return next(name for name in row if name.startswith(start))


def show_rule(chunk):
    meta = chunk["metadata"]
    whose = "OUR SHORT VERSION" if meta.get("wording") == "condensed" else "OFFICIAL WORDING"
    return f"[{chunk['chunk_id']}] {whose}\n{chunk['text']}\nPage: {meta['source_url']}"


def ask(text, help_text):
    while True:
        reply = input(f"\n{text}\n[y = yes, n = no, r = rules to judge from, q = stop]: ").strip().lower()
        if reply in {"y", "n", "q"}:
            return reply
        if reply == "r":
            print("\n" + help_text)


def questions_for(row):
    if row["AUTO_status"] != "answered":
        return [(FIRST, NO_ANSWER[row["AUTO_status"]])]
    return [(FIRST, "1. Is the answer correct, according to the rules?"),
            (OTHERS[0], "2. Do the quotes really prove what it said?"),
            (OTHERS[1], "3. Does it answer the question, with the important conditions?")]


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--sample", type=int, default=SAMPLE)
    args = parser.parse_args(argv)
    with args.sheet.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("The sheet is empty.")
    report = json.loads(args.sheet.with_suffix(".json").read_text(encoding="utf-8"))
    # Without the missed rules, a refusal caused by a failed search looks right to the reviewer.
    useful = {r["item"]["id"]: {c["chunk_id"] for c in r["result"]["retrieved"]}
              | set(r["item"].get("expected_chunk_ids", [])) for r in report["rows"]}
    corrected = {r["item"]["id"] for r in report["rows"] if r["result"].get("correction")}
    rules = {c["chunk_id"]: show_rule(c) for c in json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))}

    by_id = {r["id"]: r for r in rows}
    chosen = [by_id[i] for i in choose(rows, args.sample, corrected)]
    todo = [r for r in chosen if not r[column(r, FIRST)].strip()]
    print(f"{len(chosen) - len(todo)} done, {len(todo)} to go. Judge from the rules, not from what you expect.")
    for number, row in enumerate(todo, start=1):
        print("\n" + "=" * 70 + f"\n{number}/{len(todo)}  ({row['id']})\nQUESTION:  {row['question']}")
        print(f"\nASSISTANT:  {row['assistant_answer']}")
        if row["AUTO_status"] == "answered":
            for chunk_id in dict.fromkeys(re.findall(r"\[(chunk_\d+): ", row["claims_and_quotes"])):
                print("\n" + rules[chunk_id])
            print("\nWHAT IT SAID, AND ITS QUOTES:\n" + row["claims_and_quotes"])
        replies = {}
        for start, text in questions_for(row):
            reply = ask(text, "\n\n".join(rules[c] for c in rules if c in useful[row["id"]]))
            if reply == "q":
                print("Stopped. Finished questions are saved.")
                return
            replies[column(row, start)] = reply
        if "n" in replies.values():
            replies[column(row, "HUMAN_notes")] = input("\nWhat is wrong? A few words: ").strip()
        row.update(replies)
        save(args.sheet, rows)
    print("\nFinished. Everything is saved.")


if __name__ == "__main__":
    main()
