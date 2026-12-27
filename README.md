# LAU Academic Assistant

[![tests](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml)

**Can I repeat this course, and what would it do to my GPA?** An AI assistant that answers from the official rules, highlights the exact words that prove the answer, and stays silent when it cannot prove one.

![The planner answers a question, marks the proof in the official rule, and shows the GPA for every possible grade](docs/screenshot.png)

*The interface is real. The model's reply in this picture was scripted for the screenshot.*

> **Unofficial student project.** Not run or approved by LAU. It covers five undergraduate rules (I.1 to I.5, catalog 2026–2027). Check important decisions with your advisor.

## What is interesting here

- **Answers have to prove themselves.** Every statement carries a quote. Code checks the quote and the numbers, then a second model call checks meaning *and* relevance. One failure blocks the answer.
- **An agent that cannot invent a number.** The model chooses the tools. Plain Python does the GPA arithmetic, and only with values the student really wrote.
- **The checker is tested too,** with labelled bad answers, because an unchecked checker is only a feeling of safety.
- **Same agent, two ways:** plain Python and LangChain, with the same tools and the same test, to see what a framework adds.
- **Honest numbers.** [Section 14](#14-results-measured-and-pending) separates what was measured from what is still pending.

**Stack:** Python, FastAPI, Sentence Transformers, NumPy, Gemini, LangChain (comparison), React, TypeScript, pytest, Vitest, Docker, GitHub Actions

## 1. Objective

A wrong answer about academic rules can cost a student a semester. "I don't know" costs an email. So the goal is to **avoid confident wrong answers**, and to measure how well that works.

## 2. Architecture

```text
question
  → hide emails, long numbers, keys       privacy.py
  → find the 2 closest rules              retrieval.py
  → write separate claims, each with      generation.py   LLM call 1
    one rule ID and one exact quote
  → check every claim with code           grounding.py
  → check support AND relevance           grounding.py    LLM call 2
  → answered | refused | blocked | error  pipeline.py     + one log line
```

The terminal app, the web page, the agent and the evaluation all call `Assistant.answer()`, so what is measured is what students use.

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
| `refused` | The model found that the rules do not cover the question |
| `blocked` | An answer was written but a check failed. The student sees why, not the answer |
| `error` | Something broke: `api`, `retrieval` or `invalid_model_response`. Never counted as a refusal |

## 3. Data preparation

`data/sources/01_repeating_courses.txt` holds the official text. `build_index.py` makes one chunk per numbered rule, so no rule is cut in half, and stores the rule number, title, catalog year and link with it.

## 4. Embeddings

`all-MiniLM-L6-v2` turns each rule into 384 numbers that represent its meaning. `index_info.json` records which model made them, because vectors from two models cannot be compared.

## 5. Retrieval

The question becomes a vector too, and the two rules with the highest cosine similarity are used. With five rules, NumPy is enough and a vector database would add nothing. There is no similarity cutoff, because scores of answerable and unanswerable questions overlapped.

## 6. Generation

The model returns JSON: a verdict (`yes`, `no` or `info`) and one to four claims. A badly formed reply gets one second chance, then becomes an error. The final answer is assembled only from checked claims, and links come from our own data.

## 7. Claim-level grounding

**Layer 1, code.** Is the cited rule one of the retrieved ones? Is the quote really in that rule, and long enough to prove something? Do numbers, grades and codes come from that rule or the question? Does the claim flip its own quote?

**Layer 2, a second LLM call.** Each claim is shown next to its own rule only, and gets two separate labels:

| Label | Values |
|---|---|
| Support | `supported` the rule proves the whole claim · `partial` something is missing or misleading · `unsupported` the rule does not say it |
| Relevance | `relevant` it helps answer this question · `irrelevant` it may be true, but does not |

The answer as a whole is also checked: does it address the question, and is the yes or no right?

**Everything must pass, or the whole answer is blocked.** Deleting only the bad claim could hide a condition that changes the meaning. A missing or malformed check is an error, never a pass.

## 8. Evaluation

| Command | Measures |
|---|---|
| `python -m evals.run_retrieval` | Recall@1, 2, 3 and MRR, compared with ignoring the question |
| `python -m evals.run_grounding` | The checker itself: code, LLM and combined, with precision, recall and F1 |
| `python -m evals.run_rag` | The whole assistant: correctness, completeness, refusals, citations, speed, tokens, errors |
| `python -m evals.run_agent` | The agent: right tools and right values. Add `--agent langchain` to compare |
| `python -m evals.review_summary FILE.csv` | Your own judgement, and how often the automatic score agrees |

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

With Docker: `docker build -t lau-assistant .`, then `docker run --env-file .env -p 127.0.0.1:8000:8000 lau-assistant`

**Changing the page** needs Node.js 22. In `web/`: `npm install`, then `npm run dev` while the Python server runs. `npm run build` updates `web/dist`, which is what the server shows.

**LangChain comparison** needs Python 3.10 or newer: `pip install -r requirements-langchain.txt`, then open `experiments/plain_vs_langchain.ipynb`.

## 12. Run the tests

```powershell
pytest                   # fast, free, no key: uses fake model replies
pytest -m live           # real embedding model and real API
cd web; npm test         # the page
```

## 13. Known limitations

- **Five rules is very small.** Good retrieval scores here prove little. The questions also lean towards Rule I.1.
- By default one model both writes and checks, so it may repeat its own mistakes.
- The labels were not checked by an independent person.
- `dev.json` and `test.json` cover the same five rules. They test new wording, not new rules.
- The key-facts check looks for words. It can miss a correct answer with unusual wording.
- The privacy filter is a safety net, not anonymity. It does not recognise names, and questions go to an outside AI service.
- The planner handles one repeated course at a time, and assumes its old grade is counted in the current GPA. It does not accept WF, I or P.
- The check that numbers come from the student cannot tell *which* number is which: a "3" from "3-credit course" could be misused as a target GPA.
- No login and no limit per visitor, so do not put it on the public internet.

## 14. Results: measured and pending

| What | Result | Status |
|---|---|---|
| Code layer, 28 original claims | 10 of 18 bad claims caught, 0 of 10 good ones blocked | Measured. A development score |
| Code layer, 18 new answer cases | 0 of 12 bad answers caught, 0 of 6 good ones blocked | Measured. Code cannot judge relevance |
| Code layer, 20 real Gemini answers from the first prototype | 0 blocked | Measured |
| Retrieval, 15 first-prototype questions | Recall@1 80%, Recall@2 100% | Measured, and repeated on GitHub Actions |
| Retrieval, all 44 answerable development questions | **Recall@1 89.8%, Recall@2 98.9%, MRR 0.966**. Ignoring the question: 63.6%, 70.5%, 0.767 | Measured on GitHub Actions. One miss: S29 |
| First holdout, first prototype | 8 of 10 | Old. Says nothing about this version |
| LLM layer and combined layers | | **Pending: needs an API key** |
| Whole assistant on `dev.json` | | **Pending: needs an API key** |
| Agent on 12 messages, plain and LangChain | | **Pending: needs an API key** |
| Sealed `test.json` | | **Pending: run once, at the end** |

## Adding more rules

Best next sections, from the same [official catalog page](https://catalog.lau.edu.lb/2026-2027/undergraduate/academic-rules-procedures.php), because they are closely connected to repeating courses: the grading scale and withdrawal types, academic probation, dismissal, change of major, and course load.

1. Copy one section into `data/sources/02_name.txt`, with the same layout as file `01`. Copy the text exactly.
2. Always use a higher file number, so existing chunk IDs do not change.
3. Run `python -m lau_assistant.build_index`, and compare the chunks with the website.
4. Write new questions in new dataset files. See `docs/DATASETS.md`.
5. Then compare semantic, keyword and hybrid search again, and test the number of retrieved rules.

## Folders

`lau_assistant/` the assistant · `evals/` evaluation · `tests/` tests · `web/` React page · `experiments/` LangChain comparison · `data/` rules and vectors · `docs/` dataset notes · `archive/` the first prototype and its results

## How it was built

By Sara Darwish, with an AI coding assistant (Claude) that wrote much of the code. The first prototype is in `archive/`. [docs/DATASETS.md](docs/DATASETS.md) lists what still needs a human check.
