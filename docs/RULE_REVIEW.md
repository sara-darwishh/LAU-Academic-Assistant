# Reviewing the rules

**Status: 0 of 47 rules have been independently reviewed.** Change this line only when `rule_review.csv` shows reviews by a person.

The assistant can only be as right as its rules. Its checks compare an answer with *this project's text*, not with LAU's website. So a mistake in a rule passes every check. Only a person can find it.

## Who can review

An LAU student, advisor or staff member who **did not work on this project**. Plan a few minutes for each rule. The work can be shared: one person per source page works well. Do not look at the assistant's answers first.

## How

1. Open [`rule_review.csv`](rule_review.csv) in Excel or Google Sheets. It has one row per rule.
2. Open the link in `source_url` and find the part named in `source_section`.
3. Compare the page with `project_text`, and fill in the empty columns:

| Column | Write |
|---|---|
| `matches_official_page` | `yes`: nothing contradicts the page. `no`: a number, date, condition or meaning is different. `unclear`: the page can be read in two ways |
| `complete` | `yes`: no condition is missing that could change what a student does. `no`: something important is missing. `unclear` |
| `status` | `reviewed`, `needs a change`, or `ask LAU` |
| `reviewer` | A role, not a full name, for example `LAU student 1`. This file is public |
| `review_date` | Like `2027-01-15` |
| `notes` | What is different, with the exact words of the page |

`wording` tells you how strict to be. `official` means the text should be the page's own words, apart from small edits for layout. `condensed` means it was shortened, so the words may differ but the meaning may not.

**Check with extra care:** numbers, dates, GPA limits, "only", "unless", "at least", and who the rule is for.

`question_for_reviewer` points at places where our text could be read in two ways, or where two rules seem to disagree. They are questions, not mistakes that were found. [SOURCES.md](SOURCES.md#where-laus-own-pages-differ-or-stay-silent) lists where LAU's own pages differ.

## After the review

1. Do not change a rule silently. Write the reason in `notes` first.
2. Correct the file in `data/sources/`, change its `Last verified` date, then run:

```powershell
python -m lau_assistant.build_index --check
python -m lau_assistant.build_index
python -m evals.make_rule_review
python -m pytest
```

3. A corrected rule goes back to `not reviewed`, because nobody has checked the new text. The old decision stays in the notes.
4. A changed rule also changes what the old evaluation scores mean. Record it in [DATASETS.md](DATASETS.md), and check the labels that use this rule before any new run.
