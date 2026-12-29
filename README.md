# LAU Academic Assistant

[![tests](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml)

**Can I repeat this course? Can I change my major? Which scholarship can I get?** An AI assistant that answers from official LAU sources, highlights the words that support the answer, and is designed to refuse when it cannot support one.

![The home page: a question box, and six sections that each say what they are for](docs/screenshot.png)

**The page.** Ask in your own words on the home page, or open one of five subjects for its common questions and its rules. Point at a statement in the answer, and a line leads to the words that prove it. If a detail is missing, one click adds it. If the rules do not cover the question, such as tuition, you get the link to LAU's official page, chosen by plain code and not by the model. Only the current answer is on the page. Earlier ones are in the history, which is forgotten when the page closes. Reading the rules needs no API key. A small tool shows what every possible grade would do to your GPA after a repeat.

> **Unofficial student project.** Not run or approved by LAU. It covers 47 short rules from 9 LAU pages, last compared with the website on 28 December 2026. Check important decisions with your advisor or the LAU office.

| Topic | Covered |
|---|---|
| Repeating courses | Catalog rules I.1 to I.5, in the catalog's own wording |
| Changing major | Asking, acceptance, the form, excluding old grades, requirements for engineering |
| Transferring credits to LAU | Minimum grade, credits to complete at LAU, GPA, transcript, documents, evaluation |
| LAU students taking courses elsewhere | In Lebanon and outside Lebanon, which have different conditions |
| Scholarships | Merit, Athletic, SAT, Entrance, Honor, Competition-Based Awards |
| Need-based aid and outside donors | Grants, loans, applying, documents, conditions, LIFE, Tomooh/PepsiCo, Habib |
| Deadlines | Scholarship and financial aid applications for spring and fall 2027 |

**Not covered:** graduate students, medicine, tuition fees, US and Canadian aid, change-of-major requirements outside engineering, withdrawal, probation, and everything else. Pages, dates and gaps: [docs/SOURCES.md](docs/SOURCES.md).

## What is interesting here

- **Answers have to prove themselves.** Every statement carries a quote. Code checks the quote and the numbers, then a second model call checks meaning *and* relevance. One failure blocks the answer.
- **It asks instead of guessing.** If a rule depends on something the student did not say, such as "in Lebanon or abroad?", it asks. The model only chooses which question. The words are ours.
- **An agent that does not do its own arithmetic.** The model chooses the tools. Plain Python calculates the GPA, and only accepts values that appear in the student's message.
- **The checker is tested too,** with labelled bad answers, because an unchecked checker is only a feeling of safety.
- **An agent built two ways:** plain Python and LangChain, with the same tools and the same test messages. In one run each on 12 development messages, the plain version was fully correct on 12 and the LangChain version on 11. That is too small a test to call one better. [What happened](#plain-python-and-langchain).
- **A data pipeline for many documents:** it cleans, finds duplicates, skips what did not change and continues after a crash. Tested with 100,000 invented documents. [How it works](docs/PIPELINE.md).
- **You can see inside every answer.** Each question leaves a trace: how long search, writing and checking took, and what was refused, blocked or corrected. It keeps numbers, not words. [How to read it](#11-run-the-assistant).
- **Honest numbers.** [Section 14](#14-results-measured-and-pending) separates what was measured from what is still pending.

**Stack:** Python, FastAPI, Sentence Transformers, NumPy, Gemini, LangChain (comparison), React, TypeScript, pytest, Vitest, Docker, GitHub Actions

## 1. Objective

A wrong answer about academic rules can cost a student a semester. "I don't know" costs an email. So the goal is to **avoid confident wrong answers**, and to measure how well that works.

## 2. Architecture

```text
question
  → hide emails, long numbers, keys       privacy.py
  → find the 5 closest rules              retrieval.py
  → write separate claims, each with      generation.py   LLM call 1
    one rule ID and one exact quote
  → check every claim with code           grounding.py
  → check support AND relevance           grounding.py    LLM call 2
  → failed? correct it once, check all    pipeline.py     one attempt, no loop
    again
  → answered | refused | clarify |        pipeline.py     + one log line
    blocked | error
```

**What uses this pipeline, and what tests it**

- **Terminal and web page:** rule questions go through `Assistant.answer()`. The planner agent calls the same method when it needs a rule, limited to the repetition rules. The GPA simulator is plain arithmetic and does not use it.
- **Whole-assistant evaluation** (`evals.run_rag`): is built to test the complete pipeline by calling `Assistant.answer()`. The five-rule version was measured on `dev.json`. The wider version was measured on `dev_v2.json`. The results are in Section 14.
- **Grounding evaluation** (`evals.run_grounding`): tests the checker in `grounding.py` on its own, with prepared answers. It does not run retrieval or answer writing, so its scores say nothing about those steps.
- **Retrieval evaluation** (`evals.run_retrieval`): tests search on its own.

**The planner agent** (`agent.py`) sits on top, for questions such as "I have a 2.4 GPA over 45 credits. Can I repeat a course I got a D in, and what if I get a B?"

```text
message → model chooses tools → look_up_rules      Assistant.answer(), with all checks
          (at most 4 rounds)    calculate_repeat   gpa.py, plain arithmetic
                                ask_student        when a number is missing
        → the plan is built from tool results. Text written by the model is thrown away
```

| Result | Meaning |
|---|---|
| `answered` | Every claim, and the answer as a whole, passed all checks |
| `refused` | The documents do not cover the question. The student is told what is missing, and gets links to official LAU pages. For a change of major, the general rules are shown too |
| `clarify` | The right answer depends on a detail the student did not give |
| `blocked` | An answer was written but a check failed. The student sees why, not the answer |
| `error` | Something broke: `api`, `retrieval` or `invalid_model_response`. Never counted as a refusal |

## 3. Data preparation

Each file in `data/sources/` holds the rules from one section of one LAU page. `build_index.py` makes one chunk per rule, so no rule is cut in half, and stores with it: document, section, topic, academic year, link, the day it was last compared with the website, and whose wording it is.

- **`official`:** file 01, the five repetition rules, in the catalog's wording apart from small edits for layout.
- **`condensed`:** all other files. The project shortened the page in its own words. The web page and the terminal say so next to the quote. A condensed rule can contain a mistake that the grounding checks cannot see, because they compare answers with our text, not with the website.

Before saving, `build_index` stops if a link is not on `lau.edu.lb`, if a rule ID is used twice, or if a topic or date is wrong. It also reminds you about pages nobody compared for 180 days.

## 4. Embeddings

`all-MiniLM-L6-v2` turns each rule into 384 numbers that represent its meaning. `index_info.json` records which model made them, because vectors from two models cannot be compared.

## 5. Retrieval

The question becomes a vector too, and the five rules with the highest cosine similarity are used. With 47 rules, NumPy is enough and a vector database would add nothing. There is no similarity cutoff, because scores of answerable and unanswerable questions overlapped.

**Why five?** With five rules in total, two were enough. Among 47, two find 94.3% of what the old questions need, and five find 100%. This was chosen on the development sets, never on a sealed one. Keyword, hybrid and rank-fusion search were compared again and did not beat plain semantic search at five rules.

**Keeping policies apart.** Every rule carries its topic, and the model sees it. A search can also be limited to one topic: `retriever.only({"course_repetition"})`. The planner and the two original datasets use this, with the original two rules and the original writer prompt.

## 6. Generation

The model returns JSON: a verdict (`yes`, `no` or `info`) and one to four claims. A badly formed reply gets one second chance, then becomes an error. The final answer is assembled only from checked claims, and links come from our own data.

When the evidence covers several topics, the prompt adds instructions: use only the rule for the student's own situation, do not confuse "may ask" with "will be accepted", never turn a missing rule into a "no", and ask when the question is ambiguous. Answers about scholarships, aid and deadlines also show when our text was last compared with the website. That sentence comes from code, not from the model.

## 7. Claim-level grounding

**Layer 1, code.** Is the cited rule one of the retrieved ones? Is the quote really in that rule, and long enough to prove something? Do numbers, grades and codes come from that rule or the question? Does the claim flip its own quote?

**Layer 2, a second LLM call.** Each claim is shown next to its own rule only, and gets two separate labels:

| Label | Values |
|---|---|
| Support | `supported` the rule proves the whole claim · `partial` something is missing or misleading · `unsupported` the rule does not say it |
| Relevance | `relevant` it helps answer this question · `irrelevant` it may be true, but does not |

The answer as a whole is also checked: does it address the question, and is the yes or no right?

**One second chance.** If an answer fails, the model sees the exact reasons once and may correct it. The corrected answer goes through the same complete check, code first and then the second LLM call. If it fails again, it stays blocked. There is no third attempt, the checker is not told that it is a correction, and the five repetition rules on their own do not use this step. Both answers, the reasons and the extra requests, tokens, time and cost are kept in the evaluation report. The log gets only the numbers. `run_rag --split dev_v2 --no-correction` measures the assistant without it.

**Everything must pass, or the whole answer is blocked.** Deleting only the bad claim could hide a condition that changes the meaning. A missing or malformed check is an error, never a pass.

## 8. Evaluation

| Command | Measures |
|---|---|
| `python -m evals.run_retrieval` | Search, original questions and rules. Add `--dataset dev_v2` for the new topics, or `--all-rules` for the old questions among all rules |
| `python -m evals.run_grounding` | The grounding checker on its own: code, LLM and combined, with precision, recall and F1 |
| `python -m evals.run_rag` | The whole assistant: correctness, completeness, refusals, citations, speed, tokens, errors. Add `--split dev_v2` for the new topics |
| `python -m evals.compare OLD.json NEW.json` | Two saved runs, question by question: what got worse, better or stayed the same, and why. Free. It never opens the sealed tests |
| `python -m pipeline.benchmark` | The data pipeline: speed, memory, and whether it finds every planted duplicate and broken document. Free |
| `python -m evals.run_agent` | The agent: right tools and right values. `--agent langchain` runs the same test on the LangChain version. It stops after 60 real requests, retries included (`--max-requests`), and saves the real request and token numbers |
| `python -m evals.trace_report` | Real use, from the log: time for each step, refusals, blocked answers, corrections and errors. Not quality: nobody has checked those answers. Free |
| `python -m evals.review FILE.csv` | Shows you every doubtful answer and a random sample of the others, one at a time, for your own judgement |
| `python -m evals.review_summary FILE.csv` | Your own judgement, and how often the automatic score agrees |

`dev.json` and `test.json` belong to the original five rules and always run against those. `dev_v2.json` and `test_v2.json` run against all rules. Do not compare scores between the two generations.

API errors are counted separately and never as wrong answers. The assistant's own checker is not an independent judge, so correctness, support and relevance also have `HUMAN_` columns in the review sheet. Dataset rules and open label questions: [docs/DATASETS.md](docs/DATASETS.md).

## 9. Installation (Windows PowerShell)

Python 3.9 or newer, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It affects only this window.

## 10. Configuration

Edit `.env`, which Git ignores. Never put a key in the code.

| Setting | Meaning |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | The model that writes answers |
| `VERIFIER_MODEL` | The model that checks them. A different one is more independent |
| `LLM_RPM` | Requests per minute, shared by both |
| `LOG_QUESTIONS` | `false` by default: logs contain no question or answer text |

## 11. Run the assistant

```powershell
python ask.py            # terminal
uvicorn api:app          # web page: http://127.0.0.1:8000
```

The GPA simulator on the page works even without an API key.

**See where the time goes.** Every rule question adds one line to `logs/requests.jsonl`, which stays on your computer. Then:

```powershell
python -m evals.trace_report                      # everything
python -m evals.trace_report --since 2027-01-05   # only from this day on
```

It shows how often the assistant answered, asked back, refused, blocked or failed, and the usual and slowest time of each step: search, write, check, and both again after a correction. Waiting for the request limit is shown apart. The steps hold names and numbers only. The web server loads the search model when it starts, so wait for `Ready` in the terminal. In `ask.py` the first question is slower instead, because the model loads then. The planner's own choice of tools is not traced, only the rule questions it asks.

With Docker: `docker build -t lau-assistant .`, then `docker run --env-file .env -p 127.0.0.1:8000:8000 lau-assistant`

**Changing the page** needs Node.js 22. In `web/`: `npm install`, then `npm run dev` while the Python server runs. `npm run build` updates `web/dist`, which is what the server shows.

**LangChain comparison** needs Python 3.10 or newer: `pip install -r requirements-langchain.txt`, then open `experiments/plain_vs_langchain.ipynb`. The notebook is free and never calls a model: it reads saved reports and runs both agents with scripted replies. Every experiment is marked as measured or as an offline test.

## 12. Run the tests

```powershell
pytest                   # fast, free, no key: uses fake model replies
pytest -m live           # real embedding model and real API
cd web; npm test         # the page
```

## 13. Known limitations

- **47 rules is still small,** and the questions were written by the same side that wrote the rules. Good retrieval scores here prove little.
- **42 of the 47 rules are condensed** by this project with an AI coding assistant. Nobody has independently compared them with the LAU pages yet.
- **The information gets old.** Scholarship amounts and deadlines change every year. The assistant does not visit the website, and does not know today's date.
- **It answers one question at a time.** After it asks for a detail, the page adds the chosen detail to the question and asks again. It does not remember earlier questions.
- **LAU pages do not always agree.** The catalog asks for a grade of C to transfer a course. The Registrar's page says 10% above the other university's passing grade. The assistant uses the catalog. See [docs/SOURCES.md](docs/SOURCES.md).
- By default one model both writes and checks, so it may repeat its own mistakes.
- The labels were not checked by an independent person.
- `dev.json` and `test.json` cover the same five rules. They test new wording, not new rules. `test_v2.json` asks about rules that `dev_v2.json` does not, but the same AI coding assistant drafted both.
- The key-facts check looks for words. It can miss a correct answer with unusual wording.
- The privacy filter is a safety net, not anonymity. It does not recognise names, and questions go to an outside AI service.
- The planner handles one repeated course at a time, and assumes its old grade is counted in the current GPA. It does not accept WF, I or P.
- The check that numbers come from the student cannot tell *which* number is which: a "3" from "3-credit course" could be misused as a target GPA.
- No login and no limit per visitor, so do not put it on the public internet.

## 14. Results: measured and pending

| What | Result | Status |
|---|---|---|
| Grounding checks: code, LLM and combined | [See below](#grounding-checks) | Measured on development cases |
| Code layer, 20 real Gemini answers from the first prototype | 0 blocked | Measured on development data |
| Retrieval, 15 first-prototype questions | Recall@1 80%, Recall@2 100% | Measured, and repeated on GitHub Actions |
| Retrieval, all 44 answerable development questions | **Recall@1 89.8%, Recall@2 98.9%, MRR 0.966**. Ignoring the question: 63.6%, 70.5%, 0.767 | Measured on GitHub Actions, on development data. One miss: S29 |
| Retrieval, the same 44 questions among all 47 rules | Recall@1 85.2%, Recall@2 94.3%, **Recall@5 100%**, MRR 0.934 | Measured on development data |
| Retrieval, 54 answerable questions of `dev_v2.json`, 47 rules | Recall@1 86.1%, **Recall@5 96.3%**, MRR 0.921. Ignoring the question: 5.6%, 11.1%, 0.128 | Measured on development data. Two misses: DR3, DE4 |
| First holdout, first prototype | 8 of 10 | Old. Says nothing about this version |
| Whole assistant on `dev.json`, **five-rule version** | 68 of 69 correct, 0 wrong answers, 1 false refusal (H4) | Measured on 2026-12-28 on development data, scored automatically. Report `rag_dev_20261228-013719` |
| Human review of 20 of those answers, **five-rule version** | 20 of 20 judged correct. Quotes and relevance: 14 of 14. Agreement with the automatic score: 19 of 20 | Reviewed by the project's author. The 20 were chosen by hand, not at random |
| Whole assistant on `dev_v2.json`, all topics, first run | 60 of 69 correct, 0 wrong, 3 false refusals. 63 of 69 with the original, easier labels | Measured 2026-12-28, development data, scored automatically. Report `rag_dev_v2_20261228-170412` |
| The same, after a change to the writer prompt | 59 of 69 correct, 2 wrong, 6 false refusals, of which 4 were blocked by the checker | Measured 2026-12-28. Report `rag_dev_v2_20261228-173540` |
| The same prompt, with the one second chance and the refusal fix | **65 of 69 correct, 0 wrong**, 2 incomplete, 2 false refusals | Measured 2026-12-28, development data. Report `rag_dev_v2_20261228-175506` |
| Human review of 28 of those answers, first look | 28 of 28 judged acceptable. Quotes and relevance: 21 of 21. Agreement with the automatic score: 24 of 28 | Reviewed by the project's author, 2026-12-28 |
| The same 28, after a second look at the 4 disagreements | **24 of 28 correct.** The 4 others are DR3, DE4, DM8 and DS2 | Same reviewer, who had now seen the rules, the expected answers and the automatic scores, so it is not a blind check |
| Plain Python agent on 12 messages | 12 of 12 with the right tools and values | Measured 2026-12-28, development data. Report `agent_plain_20261228-171826` |
| Plain and LangChain loops with the same scripted tool choices | Same plan for 12 of 12 messages | Offline test without a model. Not a score for LangChain |
| LangChain agent on the same 12 messages | **11 of 12** with the right tools, 12 of 12 with the right calculator values | Measured 2026-12-28, one run, development data. Report `agent_langchain_20261228-202303` |
| Data pipeline, 100,000 **invented** documents (158 MB) | 3,690 documents per second and 27 MB of memory. All 10,079 planted duplicates and 1,940 broken documents found | Measured 2026-12-28 on a Linux machine with 2 processors. [Details and limits](docs/PIPELINE.md) |
| Data pipeline, 20,000 **invented** documents (32 MB) | 671 documents per second and 31 MB of memory. All 1,971 planted duplicates and 367 broken documents found | Measured 2026-12-29 on a Windows 11 laptop |
| Sealed `test.json`, whole assistant | | **Pending: run once, at the end** |
| Sealed `test_v2.json`, whole assistant | | **Pending: labels must be reviewed first, then run once** |

**About the first review.** The one disagreement is H4: the automatic score calls the blocked answer a false refusal, and the reviewer judged that not answering was right. Six of the 20 were not answered, H4 among them, so they had no quotes to judge. One person who built the project is not an independent reviewer, so this is a check, not a proof of accuracy.

**About the second review.** The 28 are not a random sample: they are the 4 answers scored as not correct, the 4 that used the second chance, and 20 drawn at random from the other 61. So 24 of 28 is not an accuracy for the whole set. At first the reviewer accepted all 28. For DR3 and DE4 the review tool was at fault: it showed only the rules that search had found, not the one it had missed. The reviewer then judged those two refusals wrong, because the rule exists, and DM8 and DS2 incomplete, because a missing condition could mislead a student. Both judgements are kept in the review sheet, and the tool now also shows missed rules.

**The prompt change did not raise the score.** It fixed five answers and broke six. Four of those six left out a condition, and the checker blocked them. The two "wrong" answers only said that the rules do not mention something, instead of refusing. One question of difference on 69 is too small to call one version better.

**What the second chance added.** The last two runs share the same cached first drafts, so 63 answers are identical and only the changed code makes a difference. All four blocked answers were corrected, passed every check again, and were scored correct. That cost 11 extra requests, 3 of them retries. The refusal fix changed the other two. No answer got worse. But both changes were made after seeing these failures, so the result shows that they do their job, not that they will help equally on new questions. The four that still fail are DR3 and DE4, where search does not find the rule, and DM8 and DS2, where a condition is missing and the checker let it through.

**The 68 of 69 does not describe the current version.** It was measured before the new topics, on questions that were available during development. The search now returns five rules among 47, and the prompt has more instructions. The runs on `dev_v2.json` describe the wider assistant.

### Plain Python and LangChain

The same 12 development messages, tools, safety checks and model name. One run each on 2026-12-28.

| | Plain Python | LangChain |
|---|---:|---:|
| Fully correct | 12 of 12 (95% range 76–100%) | 11 of 12 (65–99%) |
| Right tools | 12 of 12 | 11 of 12 |
| Right calculator values | 12 of 12 | 12 of 12 |
| Requests | 33, by the agent's own count | 36 really sent, 35 by the agent's own count |
| Tokens | 22,080 | 22,834 (20,911 in, 1,923 out) |
| Failed requests that were sent again | Not recorded | 2 (temporary 503 errors) |

**The one failure, P10, was not a wrong calculation.** The student asked for all possible GPAs after repeating a course with a D+. LangChain gave the calculator the right numbers, and then also searched the rules, which was not needed. A message passes only with exactly the expected tools, so it counts as a failure. The search cost two more requests. The label was not changed.

**A retry that the agent did not see.** LangChain's Google connector repeated one failed request by itself, so LangChain's own count was one too low. `evals/request_meter.py` counts where requests leave the program, and stops a run at a fixed limit.

**Limits of this experiment.** This is one evaluation of 12 development messages, not a statistically conclusive benchmark: one message of difference can be chance. The messages were written for this project and used while building it. Only the choice of tools and their values is scored, not the rule answers. The runs were about three hours apart, and the RAG pipeline behind the rule tool had changed in between, which can affect requests and tokens. Speed is not compared, because the times include waiting.

**Decision:** this project keeps the plain Python agent. LangChain did not improve the result here, and it needed extra settings to follow the same limits. All details are in `experiments/plain_vs_langchain.ipynb`.

### Grounding checks

These numbers test the **checker**, not the whole assistant: given an answer that is already labelled good or bad, does the checker reject the bad ones? A **positive** is a bad answer that should be rejected.

- **Code:** fixed rules in plain Python. The same input always gives the same result.
- **LLM:** a second model call that judges support, relevance, completeness and the yes/no verdict.
- **Combined:** rejected if either layer rejects. This is what the assistant uses.

| Dataset | Layer | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 claims | Code | 10 | 10 | 0 | 8 | 71.4% | 100.0% | 55.6% | 71.4% |
| 28 claims | LLM | 18 | 10 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% |
| 28 claims | Combined | 18 | 10 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% |
| 18 answers | Code | 0 | 6 | 0 | 12 | 33.3% | n/a | 0.0% | 0.0% |
| 18 answers | LLM | 12 | 6 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% |
| 18 answers | Combined | 12 | 6 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% |

**Reading the table**

- **Recall** matters most here: of all bad answers, how many were stopped? **Precision:** of all rejected answers, how many were really bad? **F1** combines the two. **Accuracy** counts both kinds of correct decision.
- **n/a:** the code layer rejected none of the 18 answers, so its precision is 0 divided by 0, which is undefined. Its recall is a real 0%, because it missed all 12 bad answers. Its F1 is 0%, calculated from the counts as 2TP / (2TP + FP + FN) = 0 / 12.
- The code layer cannot judge relevance or completeness, which is the problem in 7 of the 12 bad answers.
- Combined equals LLM here, so on these cases the code layer caught nothing extra. Its value is that it is free, repeatable, and saves a model call when it rejects.

**Do not read 100% as real-world accuracy.** These are development scores:

- The datasets are small. For perspective, the lower bounds of the 95% Wilson confidence intervals are approximately 82.4% for 18/18 and 75.8% for 12/12. These intervals illustrate the uncertainty associated with small samples; they do not establish real-world performance.
- The checks and the prompt were developed with these cases available, and earlier runs on the same cases came before this one. Two examples in the checker's prompt closely match test cases: "B is above B-" (G21), and "university or program" shortened to "university" (V12). Catching those two shows that the checker follows its instructions, not that it generalises.
- The labels have not been independently reviewed. G2, G3, V7 and V12 are open questions in [docs/DATASETS.md](docs/DATASETS.md).
- An independent score for the checker needs new cases, written and labelled by someone else. The sealed `test.json` tests the whole assistant, not the checker alone.

**Reproduce:** `python -m evals.run_grounding`, run on 2026-12-27 with `gemini-3.5-flash-lite` as the checker. The three reports, with every single decision, are in `evals/results/`. The code layer gives the same result every time. The LLM layer may differ, because the hosted model can change.

## Adding more rules

Good next sections, from the [official catalog page](https://catalog.lau.edu.lb/2026-2027/undergraduate/academic-rules-procedures.php): the grading scale and withdrawal types, academic probation, dismissal, and course load.

**A new page or section**

1. Create `data/sources/15_name.txt` with the same layout as the other files. Write the topic, the link, today's date as `Last verified`, and whether the wording is `official` or `condensed`. A new topic must also be added to `TOPICS` in `config.py`.
2. Always use a higher file number, and never insert a rule into an older file. Chunk IDs follow the order, and the datasets use them.
3. Run `python -m lau_assistant.build_index --check`, then `python -m lau_assistant.build_index`.
4. Add the page to `docs/SOURCES.md`. A test fails if a rule or link is missing there.
5. Write new questions in a new dataset file, and measure search again. See `docs/DATASETS.md`.

**Updating a page,** for example new deadlines: compare the file with the website, change the text and the `Last verified` date, and run the same two commands.

## Folders

`lau_assistant/` the assistant · `evals/` evaluation · `tests/` tests · `web/` React page · `experiments/` LangChain comparison · `pipeline/` data pipeline · `data/` rules and vectors · `docs/` sources and dataset notes · `archive/` the first prototype and its results

