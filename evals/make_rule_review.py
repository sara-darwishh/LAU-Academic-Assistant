"""Make docs/rule_review.csv: one row per rule, for a person who compares it with LAU's page.

Run after changing a rule:   python -m evals.make_rule_review

It never fills in a decision. Decisions already in the file stay, unless the text of that rule
changed. Then the row goes back to "not reviewed", and the old decision moves to the notes.
How to review: docs/RULE_REVIEW.md
"""
import csv
import hashlib
import json

from lau_assistant import config

PATH = config.ROOT / "docs" / "rule_review.csv"
HUMAN = ["matches_official_page (yes/no/unclear)", "complete (yes/no/unclear)", "status", "reviewer", "review_date", "notes"]
FIELDS = ["rule", "title", "wording", "source_url", "source_section", "project_text", "question_for_reviewer", *HUMAN, "text_id"]
TODO = "not reviewed"

# Things in our own text that a reader could understand in two ways, or where two rules seem to
# disagree. They are questions, not corrections: no rule was changed because of them.
QUESTIONS = {
    "I.1": "'Up to two times' and rule I.4's 'three registrations': do both mean one first try and two repeats?",
    "I.3": "Does this cover only courses already taken at LAU, or also a course not taken yet? (See H4 in DATASETS.md.)",
    "I.4": "Only WI and WP are left out of the count. Does a WF, or an ordinary W, count as a registration?",
    "I.5": "Rule I.4 says students 'will be dropped'. Is this rule a limit on that, for all cases?",
    "B.1": "'At any time', but M.1 forbids the form in the first semester, and M.4 has a deadline for engineering. Which applies when?",
    "B.2": "Is it exactly 3 courses, or courses worth up to 9 credits? (See B.3.)",
    "B.3": "'Three course grades (9 credits)': what about courses that are not worth 3 credits?",
    "M.1": "Seems to disagree with 'at any time' in B.1. Is the page clear about it?",
    "M.2": "Section A of the Admissions Guide also applies, but its content is not in this project. Is that clear enough?",
    "D.1": "The Registrar's transfer page gives another minimum (10% above the other university's passing grade). Which one is used in practice?",
    "D.3": "'Two semesters' and '30 credits': are both needed, or is one an explanation of the other?",
    "X.1": "Only in the last term before graduation, while X.4 needs more than 30 credits left. Does X.4 apply inside Lebanon at all?",
    "X.3": "'Not among the last 30 credits': is this the same condition as 'more than 30 credits left' in X.4?",
    "X.4": "Is this petition for universities in Lebanon, outside Lebanon, or both?",
    "T.4": "'Petition the school for a transfer of credits': is a result promised? Our text should not suggest it.",
    "S.3": "The date has no year. A.1 says 31 January 2027 for fall 2027. Is it the same every year?",
    "S.4": "The date has no year. A.1 says 30 May 2027 for fall 2027.",
    "S.5": "'Only one type of scholarship', but S.8 allows some awards to be combined. Is that a real exception?",
    "S.6": "The 10 to 30 percent and both GPA limits change results a lot. Please check the numbers with care.",
    "S.8": "Seems to disagree with 'only one type of scholarship' in S.5 and S.6.",
    "N.1": "A long list of majors. Is it complete and current?",
    "N.5": "'A certain number of semesters': does the page give the numbers? Our text leaves them out.",
    "N.7": "Deliberately not the full list. Is anything important missing?",
    "N.8": "Deliberately not the full list. Is anything important missing?",
    "E.2": "A long list of majors. Is it complete and current?",
    "A.2": "The page gives no deadline for continuing students. Is that still true?",
}


def text_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def make_rows(chunks, saved=()):
    old, rows = {row["rule"]: row for row in saved}, []
    for chunk in chunks:
        meta, text = chunk["metadata"], chunk["text"].split("\n", 1)[1].strip()  # the first line is the title
        row = {"rule": meta["rule_id"], "title": meta["rule_title"], "wording": meta["wording"], "source_url": meta["source_url"],
               "source_section": f"{meta['section']}: {meta['subsection']}", "project_text": text,
               "question_for_reviewer": QUESTIONS.get(meta["rule_id"], ""), **dict.fromkeys(HUMAN, ""),
               "status": TODO, "text_id": text_id(text)}
        before = old.get(row["rule"])
        if before and before["text_id"] == row["text_id"]:
            row.update({name: before[name] for name in HUMAN})
        elif before and before["status"] != TODO:
            row["notes"] = ("The rule changed after this review. Before: " + "; ".join(
                before[name] for name in HUMAN if before[name]))
        rows.append(row)
    return rows


def read(path=PATH):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        # Git and Excel on Windows change the line ends inside a cell.
        return [{k: v.replace("\r\n", "\n") for k, v in row.items()} for row in csv.DictReader(file)]


def main():
    rows = make_rows(json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8")), read())
    with PATH.open("w", encoding="utf-8-sig", newline="") as file:  # -sig: Excel then shows every letter correctly
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rules, {sum(r['status'] != TODO for r in rows)} reviewed. Saved {PATH.name}")


if __name__ == "__main__":
    main()
