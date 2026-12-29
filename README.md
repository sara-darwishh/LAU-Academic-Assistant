# LAU Academic Assistant

[![tests](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions/workflows/tests.yml)

**An AI assistant that answers questions about LAU's academic rules, marks the exact words that prove each answer, and refuses when it cannot prove one.**

![The home page: a question box and the first sections](docs/screenshot.png)

> **Unofficial student project.** Not run or approved by LAU. It covers 47 short rules from 9 LAU pages, last read on 28 December 2026. Nobody independent has reviewed them yet. Check important decisions with your advisor or the LAU office.

## The problem

Students ask questions such as "Can I repeat this course?" or "What do I need to change my major?". The answers are spread over many pages, and the conditions matter. A general chatbot can give a confident answer that is wrong. A wrong answer about an academic rule can cost a semester, while "I don't know" costs an email.

So the goal here is not to answer everything. It is to **avoid confident wrong answers**, and to measure how well that works.

## What it does

- **Proves its answers.** Every statement needs an exact quote from a rule. Code checks the quote and the numbers. Then a second model call checks the meaning. If one check fails, the student does not see the answer.
- **Asks instead of guessing** when a detail changes the answer, such as "in Lebanon or abroad?".
- **Refuses, and still helps.** If the rules do not cover a question, plain code picks a link to LAU's official page.
- **Plans course repeats with an agent.** The model chooses the tools. Plain Python calculates the GPA, and accepts only values that appear in the student's message.
- **Measures itself:** search, the checker, the whole assistant and the agent each have their own evaluation.

**Topics:** repeating courses, changing major, transferring credits, courses at other universities, scholarships, financial aid and their deadlines. **Not covered:** tuition, withdrawal, probation, graduate programs, medicine, and the change-of-major requirements of schools other than Engineering. Details: [docs/SOURCES.md](docs/SOURCES.md).

## What is finished, and what is not

| Part | Status |
|---|---|
| Question answering with both checks, one correction and clear refusals | **In the app.** Tested and evaluated on development questions |
| Repeat planner agent in plain Python, GPA calculator | **In the app.** Tested and evaluated on 12 development messages |
| Web page (React), API (FastAPI), terminal version, Docker image | **In the app.** Tested |
| Time of every step, from the log (`evals/trace_report.py`) | **In the app.** Tested |
| The same agent built with LangChain (`experiments/`) | **Experiment.** Compared with the plain one, not used by the app |
| Data pipeline for many documents (`pipeline/`) | **Separate component.** Tested and benchmarked with generated documents. The assistant does not use its output |
| Sealed tests, independent review of the rules | **Not done yet** |

## How it works

```mermaid
flowchart TD
    Q[Question] --> P[Hide emails, long numbers and keys]
    P --> R[Search: 5 closest of 47 rules]
    R --> W[Model call 1: short claims,<br/>each with one rule and one exact quote]
    W -->|a detail is missing| C[clarify]
    W -->|not in the rules| N[refused + official LAU link]
    W --> K{Check 1, code:<br/>rule, quote, numbers, grades}
    K -->|passed| L{Check 2, model call 2:<br/>meaning, relevance, yes or no}
    L -->|passed| A[answered, with the proof marked]
    K -->|failed| F[One correction,<br/>then both checks again]
    L -->|failed| F
    F -->|passed| A
    F -->|failed| B[blocked + reason + official LAU link]
```

**1. Search** (`retrieval.py`). `all-MiniLM-L6-v2` turns each rule and the question into 384 numbers. The five rules with the highest cosine similarity go to the model. For 47 rules NumPy is enough, and a vector database would add nothing. In the first prototype, with 15 questions and five rules, it also did better than keyword, hybrid and rank-fusion search. Why five: two rules contain 94.3% of what the older questions need among all 47 rules, and five contain 100%.

**2. Writing** (`generation.py`). The model returns JSON with a verdict and one to four claims. Each claim names one rule and quotes it. The final answer is put together only from checked claims, and links come from our own data, never from the model.

**3. Verification** (`grounding.py`).

| | What it checks | Good at | Cannot see |
|---|---|---|---|
| **Code** | Is the rule one of those found? Is the quote really in it? Do numbers and grades come from the rule or the question? Does the claim flip its quote? | Free, and always gives the same result | Whether the answer is relevant or complete |
| **Second model call** | Does the rule prove the whole claim? Does the answer fit the question? Is the yes or no right? | Meaning, missing conditions | Can repeat the first model's mistakes: by default both calls use the same model |

If an answer fails, the model sees the reasons once and may correct it. The correction goes through both checks again. There is no third try. The planner's rule questions, which search only the five repetition rules, do not use this step.

**What a student can get:** `answered`, `clarify` (a detail is missing), `refused` (not in the rules), `blocked` (a check failed) or `error` (something broke, never counted as a refusal).

**Limits of these checks:** they compare the answer with this project's text, not with LAU's website. If a rule here is wrong, a wrong answer can pass.

### The planner agent, built two ways

For questions such as "I have a 2.4 GPA over 45 credits. Can I repeat a course I got a D in, and what if I get a B?"

```text
message → model chooses tools → look_up_rules      the assistant above, with its checks
          (at most 4 rounds)    calculate_repeat   gpa.py, plain arithmetic
                                ask_student        when a number is missing
        → the plan is built from tool results. The model's own words are thrown away
```

| | Plain Python (`lau_assistant/agent.py`) | LangChain (`experiments/langchain_agent.py`) |
|---|---|---|
| Who runs the loop | Our own short loop | `create_agent` |
| Tools and safety checks | The same `ToolBox` class | The same `ToolBox` class |
| Retries | One place in our code | Partly inside LangChain's connector, where our count does not see them |
| 12 development messages, one run each | 12 fully correct | 11 fully correct: one extra, unneeded search |

This is too small a test to call one better. The app uses the plain version, because LangChain did not improve the result and needed extra settings to follow the same limits. [What happened](docs/EVALUATION.md#plain-python-agent-and-langchain-agent).

### The data pipeline (separate)

`pipeline/` prepares many documents for an assistant: clean, check, find duplicates, split, save in SQLite. A second run skips what did not change, and a stopped run continues where it was. On a Windows 11 laptop it handled 20,000 **generated** documents in 29.8 seconds with 31 MB of memory, and found every planted duplicate and broken document. Real pages are messier. [How it works, and all measurements](docs/PIPELINE.md).

## Results

**All of these are development scores.** The questions, labels and rules come from this project, and settings were chosen while looking at them. They are not proof of accuracy for real students.

| What | Result | Reviewed by |
|---|---|---|
| Whole assistant, 69 questions on all topics | **65 correct, 0 wrong**, 2 incomplete, 2 wrongly refused | Automatic score. The author judged 28 of these answers by hand: 24 correct on a second look |
| The rule was among the five found, 54 questions | 96.3% (recall@5) | Automatic, repeated on every push |
| The checker, 28 labelled claims | Code alone stops 10 of 18 bad ones, both checks stop 18 of 18. No good one stopped | Labels not reviewed independently. Its prompt was improved on these cases |
| The checker, 18 labelled answers | Code alone stops 0 of 12 bad ones, both checks stop 12 of 12. No good one stopped | The same |

How the scores are made, earlier runs, failures and the source of every number: **[docs/EVALUATION.md](docs/EVALUATION.md)**. Dataset rules and open label questions: [docs/DATASETS.md](docs/DATASETS.md).

## Run it

You need **Python 3.9 or newer** (3.12 or newer for the LangChain experiment with the listed versions), and for real answers an API key for a model with an OpenAI-compatible API. It was developed with Gemini. The commands are for Windows PowerShell.

```powershell
git clone https://github.com/sara-darwishh/LAU-Academic-Assistant.git
cd LAU-Academic-Assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

On macOS or Linux, use `source .venv/bin/activate` and `cp .env.example .env`. If PowerShell blocks the activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. The install includes PyTorch, so it is large. If a newer package version causes a problem, add `-c constraints.txt` to use the versions of the last full test run (Python 3.12 or newer).

Put your key in `.env`. Git ignores this file. Never put a key anywhere else.

| Setting | Meaning |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | The model that writes answers |
| `VERIFIER_MODEL` | The model that checks them. A different one is more independent |
| `LLM_RPM` | Requests per minute, shared by both |
| `LOG_QUESTIONS` | `false` by default: the log has no question or answer text |

```powershell
python -m uvicorn api:app    # web page: wait for "Ready", then open http://127.0.0.1:8000
python ask.py                # terminal
```

The first start downloads the embedding model. Without a key, the rules and the GPA calculator still work.

**Docker:** `docker build -t lau-assistant .`, then `docker run --env-file .env -p 127.0.0.1:8000:8000 lau-assistant`

**A demonstration in 2 to 3 minutes:** [docs/DEMO.md](docs/DEMO.md)

## Test it

| Command | Needs a key? | What it does |
|---|---|---|
| `python -m pytest` | No, offline | More than 500 tests with fake model replies |
| `cd web`, `npm ci`, `npm test` | No | Tests of the web page. Needs Node.js 22 |
| `python -m evals.run_grounding --code-only` | No, offline | The code checks on 46 labelled cases |
| `python -m evals.run_retrieval --dataset dev_v2` | No, but downloads the embedding model | Does search find the right rule? |
| `python -m evals.trace_report` | No, offline | How long each step of your own questions took. [How to read it](docs/EVALUATION.md#where-the-time-goes) |
| `python -m pipeline.benchmark` | No, offline | Speed, memory and correctness of the data pipeline |
| `python -m pytest -m live` | **Yes, sends real requests** | A few tests with the real model |
| `python -m evals.run_rag --split dev_v2` | **Yes, sends real requests** | The whole assistant on 69 questions |
| `python -m evals.run_agent` | **Yes, sends real requests** | The agent on 12 messages. Stops after 60 requests |

[GitHub Actions](.github/workflows/tests.yml) runs everything that needs no key on every push, except the benchmark: the tests on Python 3.9 and 3.12, the page, the Docker image, and the search scores with the real embedding model. The LangChain comparison is in `experiments/plain_vs_langchain.ipynb`, which never calls a model. It needs `pip install -r requirements-langchain.txt`.

**Changing the page:** run `npm run dev` in `web/` while the Python server runs. `npm run build` updates `web/dist`, which is what the server shows.

## Known limitations

- **Most rules are summaries.** 42 of the 47 are shortened from LAU's pages. **0 of 47 have been independently reviewed so far.** The review checklist for all 47 rules: [docs/RULE_REVIEW.md](docs/RULE_REVIEW.md).
- **The questions and labels are not independent.** They were written together with the rules, prompts and code.
- **The information gets old.** Amounts and deadlines change every year. The assistant does not visit the website and does not know today's date.
- **LAU pages do not always agree.** For the minimum grade to transfer a course, the assistant uses the catalog. See [docs/SOURCES.md](docs/SOURCES.md).
- **It is slow.** Two model calls take several seconds, and more when the provider is busy. The answer cannot be shown before it is checked.
- **One question at a time.** It does not remember earlier questions.
- The privacy filter catches emails and long numbers, not names. Questions go to an outside AI service.
- The planner handles one course at a time, assumes that its old grade is counted in the current GPA, and does not accept WF, I or P. It cannot tell *which* number is which, so a "3" from "3-credit course" could be used as a target GPA.
- **No login and no limit per visitor,** so do not put it on the public internet.

## Next

1. An independent person reviews the rules and the labels.
2. The two sealed tests run once, at the end.
3. A different model for the second check, measured against the current one.

## Folders

`lau_assistant/` the assistant · `api.py`, `web/` the page · `ask.py` terminal · `evals/` evaluation and saved reports · `tests/` tests · `experiments/` LangChain comparison · `pipeline/` data pipeline · `data/` rules and vectors · `docs/` documentation · `archive/` the first prototype and its results

**Adding or updating rules:** [docs/SOURCES.md](docs/SOURCES.md#adding-or-updating-rules)
