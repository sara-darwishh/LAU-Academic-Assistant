# The data pipeline

It prepares many documents for an AI assistant. It is separate from the assistant: the 47 checked rules in `data/` are only read, never changed, and the assistant does not use the pipeline's output yet.

```
folder or .jsonl → read → clean → check → split into parts → save (SQLite)
                     ↑                          one batch of 500 at a time
              skip what did not change
```

```powershell
python -m pipeline.run data/sources                      # the real rule files
python -m pipeline.run documents.jsonl --workers 4
python -m pipeline.benchmark --documents 20000           # invented documents, free
```

Python's standard library is enough. No model is used and nothing is downloaded.

## Decisions

| Problem | What it does | Why |
|---|---|---|
| The input is larger than memory | Reads one document at a time and keeps at most 500 | Memory stays the same for 20,000 and 100,000 documents |
| Most documents did not change | Compares a fingerprint of the raw text, and skips equal ones | A second run only does the new work |
| The run is stopped in the middle | Saves each batch completely or not at all | Start it again and it continues. The end result is identical |
| Two documents have the same words | Saves the text once, under the fingerprint of its cleaned words. Documents point to it | If one copy is deleted, the other still has its text |
| A document is broken | Saves it with a reason and goes on | Nothing disappears without a trace |
| A document left the input | Forgets it, but only after the whole input was read | A stopped run can never delete good documents |
| Wrong input for a database | Refuses | Otherwise every document would look deleted |
| The cleaning code changes | `VERSION` is part of the fingerprint | Raise it, and everything is processed again |

## Results

**Real files:** the 14 rule files give 14 good documents and 27 parts, with no problem. That is a small test.

**Large test: invented documents.** They are made from a word list, so they test size and correctness, not real pages. Each time was measured once, so small differences mean nothing.

**20,000 documents, 32 MB, on a Windows 11 laptop** (16 logical processors, Python 3.14, 2026-12-29, [report](../evals/results/pipeline_benchmark_20261229-171605.json)):

| Run | Seconds | Documents per second | Most memory | Processed |
|---|---:|---:|---:|---:|
| First run | 29.8 | 671 | 31 MB | 20,000 |
| Again, nothing changed | 1.0 | 20,822 | 31 MB | 0 |
| Again, 185 documents changed | 2.0 | 10,247 | 31 MB | 185 |
| Continued after a forced stop | 35.7 | 560 | 32 MB | 18,000 |
| First run, 4 processes | 22.4 | 893 | 36 MB, main process only | 20,000 |

The generator counts what it plants, so the benchmark can check the answer. The pipeline found all 1,971 duplicates and all 367 broken documents, and nothing else. Every way of running gave the same database.

**These times vary a lot.** Continuing after the stop took longer than the first run, although it had less to do.

**Four processes were 33% faster,** not four times. Only cleaning and splitting run in parallel. Reading and saving do not. One process is the default.

### The same benchmark on another computer

**This was not the author's laptop.** It is a second run on a separate Linux machine, to see what happens with five times more documents.

**100,000 documents, 158 MB, on a Linux machine** (2 processors, Python 3.12, 2026-12-28, [report](../evals/results/pipeline_benchmark_20261228-linux.json)):

| Run | Seconds | Documents per second | Most memory | Processed |
|---|---:|---:|---:|---:|
| First run | 27.1 | 3,690 | 27 MB | 100,000 |
| Again, nothing changed | 1.0 | 98,342 | 27 MB | 0 |
| Again, 906 documents changed | 3.3 | 30,463 | 27 MB | 906 |
| Continued after a forced stop | 26.2 | 3,810 | 27 MB | 90,000 |
| First run, 2 processes | 24.8 | 4,032 | 31 MB, main process only | 100,000 |

It also found every planted problem (10,079 duplicates and 1,940 broken documents), and used 27 MB of memory, although the input was five times larger. It was about 5 times faster than the laptop. The reason was not measured.

## Limits

- The large tests use generated documents. Real pages are messier, so the speed and the number of problems will differ.
- Duplicates are found only if the cleaned words are exactly the same. Two texts with one different word count as different.
- HTML cleaning is simple. It drops menus, headers, footers and scripts, and a table becomes separate lines.
- It does not download pages, and it does not make embeddings.
- It runs on one computer. It is not a distributed system.
