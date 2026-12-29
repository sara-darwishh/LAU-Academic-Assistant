# Demonstration plan: 2 to 3 minutes

Everything in this plan is real: the running app, the real model and saved reports. Nothing is scripted or simulated. Model replies can change a little from day to day, so **rehearse once, and say what is really on the screen**.

## Before recording

```powershell
.venv\Scripts\python.exe -m uvicorn api:app
```

1. Wait for `Ready` in the terminal, then open http://127.0.0.1:8000.
2. Rehearse both questions below. This sends real requests, usually 2 to 4 for each answered question.
3. Clear the history. Close `.env` and every window that shows a key, an email or private files.
4. Open three browser tabs: the app, the repository on GitHub, and [EVALUATION.md](EVALUATION.md).
5. Open a second terminal in the project folder.

## The recording

| Time | Show | Say, in your own words |
|---|---|---|
| 0:00 to 0:20 | The home page | "A wrong answer about an academic rule can cost a student a semester. This assistant answers questions about LAU's rules, and has to prove every answer. It is my own unofficial project." |
| 0:20 to 1:00 | Ask: **What do I need to move from biology into computer engineering?** While it works, say what happens | "It searches 47 rules for the five closest. The model writes short claims, each with an exact quote. Then code checks the quote and the numbers, and a second model call checks the meaning." |
| 1:00 to 1:20 | Point at each statement. The yellow words and the line move. Click "Read the official page" | "This is the rule it found, and these are the exact words that prove this sentence. This rule is a shortened version, and the page says so." |
| 1:20 to 1:45 | Ask: **How much is the tuition for computer engineering?** | "Tuition is not in its rules, so it does not guess. Plain code, not the model, gives the link to LAU's official page." |
| 1:45 to 2:15 | Second terminal: the command below | "I also test the checker itself, with answers that are wrong on purpose. The free code checks stop 10 of 18 bad claims and block no good one. They cannot judge meaning. That is why there is a second model call." |
| 2:15 to 2:45 | The diagram in the README, then the results in EVALUATION.md | "On 69 development questions, 65 were scored correct and none wrong. Those questions were written for this project, so this is not proof of real accuracy. Next, someone independent reviews the rules." |

The checker, offline and free:

```powershell
.venv\Scripts\python.exe -m evals.run_grounding --code-only
```

Show the part `grounding_cases.json | code`. "PENDING" for the LLM layer only means that this command did not run it. The command saves a small new report in `evals/results/`. You do not need to commit it.

## If something goes wrong

- **The first question gets no answer:** Gemini may be busy. Try again, or cut and record that part again. Do not edit an answer into the video.
- **The wait is long:** 5 to 20 seconds is common, and it can be longer when Gemini is busy. Use it to explain the checks, or cut the wait and write "wait shortened" on the video.
- **The tuition question gets another reply:** show what it does and explain it honestly.
- **A blocked answer:** this happens rarely and cannot be ordered. If it happens while you rehearse, it is a good example of the checks. Do not promise it.

## Do not say

- That it is accurate for real students, or that LAU uses or approves it.
- That students have tested it, until they have.
- That the 47 rules were independently checked, until [the review](RULE_REVIEW.md) is done.
- That the data pipeline feeds the assistant. It is a separate component.
- That LangChain runs the app. It is a comparison.

## Questions an engineer may ask

| Question | Where the answer is |
|---|---|
| Why no vector database? | 47 rules. NumPy compares them all at once |
| What if the checker is wrong too? | By default one model writes and checks, so it can repeat a mistake. A different `VERIFIER_MODEL` is the next experiment |
| What failed? | DR3 and DE4: search missed the rule. DM8 and DS2: a condition was missing and the checker let it pass. See [EVALUATION.md](EVALUATION.md) |
| Why not LangChain? | Same tools, 12 messages, one run each: no better result, and more settings to follow the same limits |
