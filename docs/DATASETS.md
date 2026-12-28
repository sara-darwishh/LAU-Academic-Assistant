# Datasets: rules, history and open questions

## Rules

1. Never change an expected answer to improve a score. If a label is wrong, write it here first, then change it, then accept the new fingerprint: `python -m evals.datasets_info --accept`.
2. `test.json` and `test_v2.json` are sealed. Run each once, after the prompts, settings and rules are final. Never tune anything with them.
3. Every evaluation report stores the fingerprint of its dataset, so old and new scores are never mixed up.
4. Development and test results are saved in separate files and reported separately. A score on data that was available during development is never called a test result.

## What has been used for what

| File | Size | History |
|---|---:|---|
| `dev.json` | 69 questions | Used during development. Contains the first holdout set (IDs starting with H), which stopped being unseen when the prompt was changed after two of its questions failed |
| `test.json` | 24 questions | **Sealed.** Never run against any version of the assistant. Drafted with an AI coding assistant, together with an earlier version of the code |
| `dev_v2.json` | 69 questions | All topics. Drafted with an AI coding assistant from the 47 rules, before the number of retrieved rules was chosen. That number was then chosen with it, so its scores are development scores. The writer prompt, the second chance and the refusal fix were all made after runs on it, 2026-12-28 |
| `test_v2.json` | 24 questions | **Sealed.** Never run, not even for search. Drafted by the same AI coding assistant that wrote the rules, prompt and code, so it is **not independent**. **Its labels have not been reviewed** |
| `grounding_cases.json` | 28 claims | Drafted with an AI coding assistant. Labels unchanged since they were written. The code checks were improved while looking at these cases, so the code-layer score on them is a development score. The verifier prompt was later revised during development, so the LLM and combined scores are development scores too. One example in that prompt closely matches case G21 |
| `answer_cases.json` | 18 answers | Drafted with an AI coding assistant to test relevance, completeness and yes/no verdicts, which the 28 cases do not contain. Used during development, so its scores are development scores. One example in the verifier prompt closely matches case V12, whose label is still an open question below |
| `agent_cases.json` | 12 messages | Drafted with an AI coding assistant to test tool choice and values. Used during development, so its scores are development scores. Run once with the plain agent and once with the LangChain agent, 2026-12-28. Labels unchanged |

**Scope.** `dev.json` and `test.json` always run against the five repetition rules they were written for. `dev_v2.json` and `test_v2.json` run against all rules. `evals/datasets_info.py` sets this, so an old score is never mixed with a new one.

`test.json` measures the whole assistant. It does not measure the grounding checker on its own. For that, new cases are needed, written and labelled by someone who did not work on the prompt.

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

| H4 | "Can I complete an LAU course at another university and transfer it back?" is labelled "no" from Rule I.3, which is about courses *already taken* at LAU. The question does not say that. The assistant's answer was blocked, which the automatic score counts as a false refusal. The author's review judged that not answering was right. The label and the score were not changed |
| DM3 | The catalog says that the request goes to "the school concerned". It does not say who makes the final decision |
| DT5 | The question asks for credits. Must the answer also mention the two semesters of residency? |
| DS1 | Must a complete list also name the Competition-Based Awards? |
| DR3, DE4, DM8, DS2 | Decided by the author on 2026-12-28: the labels are right and the assistant's answers were not good enough. The first look had accepted them. Nothing was changed in the dataset |
| P10 (`agent_cases.json`) | The label allows only the calculator. The LangChain agent used it with the right numbers, and also searched the rules. The extra search is counted as a failure. Is it a mistake, or only unnecessary? |
| DA1 to DA5 | Is asking back the only good answer, or is a full answer for every case also fair? It is scored as `missed_question`, not as wrong |

## The second generation (`_v2`)

- **Categories:** `answerable`, `tricky` (invites a wrong yes or no), `multi` (needs two rules or two parts), `confusable` (a similar policy gives another answer), `unanswerable`, `ambiguous` (the assistant should ask back).
- **Extra fields:** `topic`, `expected_status: "clarify"` with `clarify_about`, and `also_accept` for a second fair verdict, for example "info" for a yes that depends on conditions.
- **Split by rule:** for the new topics, no rule is used in both files. The repetition rules I.1 and I.3 appear in both, with different questions.
- **Before running `test_v2.json`:** someone who did not build the project should check every label against the LAU pages, without seeing the assistant's answers. Record changes here first.

### Change log of `dev_v2.json`

**2026-12-28, after the first full run: three labels made stricter.** The first run scored 63 of 69. Reading the answers showed that some were called correct although an important condition was missing. For example, DM1 said that a change of major can be requested at any time, but not that acceptance is not guaranteed. The expected answers already contained these conditions, but the key facts did not check them.

| ID | New key fact |
|---|---|
| DM1 | Acceptance is not guaranteed, or depends on conditions |
| DM8 | Only grades of B- or lower can be excluded |
| DE6 | More than 30 credits must be left |

With the stricter labels, the same answers score 60 of 69. No label was made easier.

Some "not covered" questions in `dev.json`, such as U6, U10, S23 and S25, are answerable now. Their labels were not changed: they are right for the five rules that file is tested against.

## When you add more rules

Do not edit the old files. Create the next generation, and split it by rule again.
