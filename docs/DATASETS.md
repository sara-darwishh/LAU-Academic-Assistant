# Datasets: rules, history and open questions

## Rules

1. Never change an expected answer to improve a score. If a label is wrong, write it here first, then change it, then accept the new fingerprint: `python -m evals.datasets_info --accept`.
2. `test.json` is sealed. Run it once, after the prompts, settings and rules are final. Never tune anything with it.
3. Every evaluation report stores the fingerprint of its dataset, so old and new scores are never mixed up.
4. Development and test results are saved in separate files and reported separately.

## What has been used for what

| File | Size | History |
|---|---:|---|
| `dev.json` | 69 questions | Used during development. Contains the first holdout set (IDs starting with H), which stopped being unseen when the prompt was changed after two of its questions failed |
| `test.json` | 24 questions | Never run against any version of the assistant. Written by Claude, together with the earlier version of the code |
| `grounding_cases.json` | 28 claims | Unchanged. The code checks were improved while looking at these cases, so the code-layer score on them is a development score |
| `answer_cases.json` | 18 answers | New. Written by Claude to test relevance, completeness and yes/no verdicts, which the 28 cases do not contain |
| `agent_cases.json` | 12 messages | New. Written by Claude to test tool choice and values |

No person has independently checked the labels yet. **Ask a classmate to check them against the catalog.** The checker should not see the assistant's answers first.

## Labels that need a human decision

Nothing below was changed. These are questions for a reviewer.

| ID | Why it is unclear |
|---|---|
| G2 | The question "Does a WF count?" does not say count as what |
| G3 | "Yes" for a C+ is right about the grade, but does not mention the limit of two repeats. Is that complete enough? |
| H1 | The saved result expected `chunk_1` and `chunk_4`. The label now expects only `chunk_4`. It was changed after the question failed |
| S23 | "Can I transfer credits from another university to LAU?" is marked as not covered, but Rule I.2 implies that such transfers happen |
| S29 | Either `chunk_1` or `chunk_4` proves the answer, so either citation is accepted |
| T5 | The rule says an Incomplete cannot be *repeated*. Could a student read "sign up again" differently? |
| T6 | Depends on whether the WF happened during a repeat. The label assumes it did |
| T9 | Assumes that WI is the only registration that does not count |
| T10 | Rule I.5 also limits when a student is dropped. Should `chunk_5` be required as well? |
| V7 | Is an answer to one half of a two-part question "incomplete", or acceptable? |
| V12 | "Dropped from the university" leaves out "or the program". Misleading, or a fair summary? |

If a reviewer changes a T label, do it **before** the final run and record it here.

## When you add more rules

Some questions marked "not covered" will become answerable. Do not edit the old files. Create `dev_v2.json` and `test_v2.json`, and split them by rule, so that no rule appears in both.
