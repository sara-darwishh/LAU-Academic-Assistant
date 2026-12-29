# Evaluation

**Everything here was measured on development data.** The questions, labels, rules and code all come from this project, and many settings were chosen after looking at these questions. The scores show what was tried and what changed. They do not show how accurate the assistant would be for real students. The two sealed tests have never been run.

## Results

| What | Result | Status |
|---|---|---|
| Grounding checks: code, LLM and combined | [See below](#the-checker-on-its-own) | Measured on development cases |
| Code layer, 20 real Gemini answers from the first prototype | 0 blocked | Measured on development data |
| Retrieval, 15 first-prototype questions | Recall@1 80%, Recall@2 100% | Measured on GitHub Actions |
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
| Sealed `test.json`, whole assistant | | **Pending: run once, at the end** |
| Sealed `test_v2.json`, whole assistant | | **Pending: labels must be reviewed first, then run once** |

**About the first review.** The one disagreement is H4: the automatic score calls the blocked answer a false refusal, and the reviewer judged that not answering was right. Six of the 20 were not answered, H4 among them, so they had no quotes to judge. One person who built the project is not an independent reviewer, so this is a check, not a proof of accuracy.

**About the second review.** The 28 are not a random sample: they are the 4 answers scored as not correct, the 4 that used the second chance, and 20 drawn at random from the other 61. So 24 of 28 is not an accuracy for the whole set. At first the reviewer accepted all 28. For DR3 and DE4 the review tool was at fault: it showed only the rules that search had found, not the one it had missed. The reviewer then judged those two refusals wrong, because the rule exists, and DM8 and DS2 incomplete, because a missing condition could mislead a student. Both judgements are kept in the review sheet, and the tool now also shows missed rules.

**The prompt change did not raise the score.** It fixed five answers and broke six. Four of those six left out a condition, and the checker blocked them. The two "wrong" answers only said that the rules do not mention something, instead of refusing. One question of difference on 69 is too small to call one version better.

**What the second chance added.** The last two runs share the same cached first drafts, so 63 answers are identical and only the changed code makes a difference. All four blocked answers were corrected, passed every check again, and were scored correct. That cost 11 extra requests, 3 of them retries. The refusal fix changed the other two. No answer got worse. But both changes were made after seeing these failures, so the result shows that they do their job, not that they will help equally on new questions. The four that still fail are DR3 and DE4, where search does not find the rule, and DM8 and DS2, where a condition is missing and the checker let it through.

**The 68 of 69 does not describe the current version.** It was measured before the new topics, on questions that were available during development. The search now returns five rules among 47, and the prompt has more instructions. The runs on `dev_v2.json` describe the wider assistant.

## Plain Python agent and LangChain agent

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

## The checker on its own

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
- The checks and the prompt were developed with these cases available. **An earlier run on the same day scored lower:** both checks together stopped 17 of 18 bad claims (G21 was missed) and 10 of 12 bad answers (V11 and V12 were missed). The checker's prompt was changed after that run, so the 100% comes from the same cases that showed what to change. Two examples in the checker's prompt closely match test cases: "B is above B-" (G21), and "university or program" shortened to "university" (V12). Catching those two shows that the checker follows its instructions, not that it generalises.
- The labels have not been independently reviewed. G2, G3, V7 and V12 are open questions in [DATASETS.md](DATASETS.md).
- An independent score for the checker needs new cases, written and labelled by someone else. The sealed `test.json` tests the whole assistant, not the checker alone.

**Reproduce:** `python -m evals.run_grounding`, run on 2026-12-27 with `gemini-3.5-flash-lite` as the checker. The three reports, with every single decision, are in `evals/results/`. The code layer gives the same result every time. The LLM layer may differ, because the hosted model can change.

## Commands

**Free, offline, no API key:** `run_grounding --code-only`, `compare`, `trace_report`, `review`, `review_summary`. `run_retrieval` needs no key either, but downloads the embedding model the first time.

**Live, needs an API key and sends real requests:** `run_grounding`, `run_rag`, `run_agent`.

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

API errors are counted separately and never as wrong answers. The assistant's own checker is not an independent judge, so correctness, support and relevance also have `HUMAN_` columns in the review sheet. Dataset rules and open label questions: [DATASETS.md](DATASETS.md).

## Where the time goes

Every rule question adds one line to `logs/requests.jsonl`, which stays on your computer. Then:

```powershell
python -m evals.trace_report                      # everything
python -m evals.trace_report --since 2026-12-29   # only from this day on
```

It shows how often the assistant answered, asked back, refused, blocked or failed, and the usual and slowest time of each step: search, write, check, and both again after a correction. Waiting for the request limit is shown apart. The steps hold names and numbers only, never the words of a question.

This is about time and use, not quality: nobody has checked those answers. The planner's own choice of tools is not traced, only the rule questions it asks.

## Limits of the automatic score

- The key-facts check looks for words. It can miss a correct answer with unusual wording.
- `dev.json` and `test.json` cover the same five rules. They test new wording, not new rules.
- By default one model both writes and checks, so it may repeat its own mistakes.

## Where each number comes from

Every score above can be counted again from a file in `evals/results/`. `tests/test_reported_numbers.py` does this for the main ones and fails if a page and a report disagree.

| Number | Source | What it measures |
|---|---|---|
| 47 rules, 42 condensed, 9 pages | `data/chunks.json` | How much text the assistant has. Not how good it is |
| 68 of 69 | `rag_dev_20261228-013719.json` | The older five-rule version, on `dev.json` |
| 60, 59 and 65 of 69 | `rag_dev_v2_20261228-170412`, `-173540` and `-175506` | All rules, on `dev_v2.json`. The first file says 63: it was saved before three labels became stricter. `evals.compare` scores it again with today's labels and gives 60 |
| 20 of 20, and 28 of 28 | The two `.csv` files with filled `HUMAN_` columns | The author's own judgement |
| 24 of 28 | The `HUMAN_notes` column of `rag_dev_v2_20261228-175506.csv` | The second look. The first answers stay in the other columns |
| 12 of 12, 33 requests, 22,080 tokens | `agent_plain_20261228-171826.json` | Tool choice and values, counted by the agent |
| 11 of 12, 36 requests, 22,834 tokens | `agent_langchain_20261228-202303.json` | The same, counted where requests leave the program |
| TP, TN, FP, FN of the checker | `grounding_*_20261227-233504.json` | Prepared good and bad answers, not real use |
| 0 of 20 blocked | `archive/evaluation_full_results.json`, counted again by `tests/test_grounding.py` | The code checks on real answers of the first prototype |
| 8 of 10 | `archive/holdout_results.json` | The first prototype |
| 17 of 18 and 10 of 12, the earlier run | `grounding_llm_20261227-220200.json` and `grounding_combined_20261227-220200.json` | The checker with its older prompt |
| Search recall and MRR | The `docker` job of [GitHub Actions](https://github.com/sara-darwishh/LAU-Academic-Assistant/actions) | Whether search finds the labelled rule. Nothing about the answer |
| Pipeline speed and memory | `pipeline_benchmark_*.json`, see [PIPELINE.md](PIPELINE.md) | Invented documents on one computer |
