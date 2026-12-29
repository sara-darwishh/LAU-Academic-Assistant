"""How fast is the pipeline, how much memory does it need, and does it find every planted problem?

Run:  python -m pipeline.benchmark                          20,000 invented documents
      python -m pipeline.benchmark --documents 100000

The documents are INVENTED from a word list. They test size and correctness, not real pages: real
pages are messier. The generator knows how many duplicates and broken documents it made, so the
results can be checked exactly. Nothing is downloaded and no model is used.
"""
import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
WORDS = ("student course credit semester grade transfer major faculty office request form deadline approval "
         "scholarship tuition program requirement average repeat petition campus registrar advisor council "
         "may must should can will not only before after during each every new current final official written "
         "the a of to in for with and or if when unless").split()


def invented_text(rng):
    return "\n\n".join(" ".join(rng.choices(WORDS, k=rng.randint(30, 90))).capitalize() + "."
                       for _ in range(rng.randint(2, 6)))


def make_documents(path, count, seed=0, changed=0.0):
    """Write count lines and return what was planted. changed: this part gets a new sentence."""
    rng, change, planted, originals = random.Random(seed), random.Random(seed + 1), Counter(), []
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for number in range(count):
            kind = rng.random()
            document = {"id": f"doc-{number:07}", "text": ""}
            if kind < 0.01:
                file.write(f'{{"id": "doc-{number:07}", "text": broken\n')
                planted["not a valid line"] += 1
                continue
            if kind < 0.02:
                document["text"] = "Page not found."
                planted["too short"] += 1
            elif kind < 0.12 and originals:
                text = rng.choice(originals)  # the same words in another form
                document["text"] = (text.replace(" ", "  ").replace("\n", "\r\n") if kind < 0.07 else
                                    "<html><nav>Menu</nav><body><p>" + text.replace("\n\n", "</p><p>") + "</p></body></html>")
                planted["duplicates"] += 1
            else:
                document["text"] = invented_text(rng)
                if len(originals) < 1000:
                    originals.append(document["text"])
                elif change.random() < changed:  # never one that has a duplicate
                    document["text"] += f"\n\nThis paragraph was added later to document number {number}."
                    planted["changed"] += 1
            file.write(json.dumps(document) + "\n")
    return dict(planted)


def peak_memory_mb():
    """The most memory this process has used, on Windows, macOS or Linux."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "e", "f")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        read = kernel.K32GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        return round(counters.PeakWorkingSetSize / 1e6) if read(kernel.GetCurrentProcess(), ctypes.byref(counters),
                                                                counters.cb) else None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1e6 if sys.platform == "darwin" else 1e3))


def start(input_path, db, workers=1):
    """Each measurement gets its own process, so the memory of one does not count for the next."""
    code = ("import json, sys; from pipeline.run import run; from pipeline.benchmark import peak_memory_mb; "
            "r = run(sys.argv[1], sys.argv[2], int(sys.argv[3])); r['peak_memory_mb'] = peak_memory_mb(); "
            "print(json.dumps(r))")
    return subprocess.Popen([sys.executable, "-c", code, str(input_path), str(db), str(workers)],
                            cwd=ROOT, stdout=subprocess.PIPE, text=True)


def measure(*args):
    process = start(*args)
    output, _ = process.communicate()
    if process.returncode:
        raise SystemExit("A measured run failed. The message is above.")
    return json.loads(output)


def stop_in_the_middle(input_path, db, count):
    """Kill a run when it has saved a part, like a crash or a power cut. Returns how much was saved."""
    import sqlite3
    process, saved = start(input_path, db), 0
    while process.poll() is None and saved < count * 0.1:
        time.sleep(0.02)
        try:
            with closing(sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)) as reader:
                saved = reader.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        except sqlite3.OperationalError:  # the file or the table is not there yet
            pass
    finished = process.poll() is not None
    process.kill()
    process.communicate()
    return None if finished else saved


@contextmanager
def temporary_folder(tries=20, wait=0.5):
    """Windows cannot delete a file that any program still has open, such as a virus scanner. So try
    again for a while. A folder that stays must not cost us the results: say where it is."""
    folder = Path(tempfile.mkdtemp(prefix="pipeline_benchmark_"))
    try:
        yield folder
    finally:
        for _ in range(tries):
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                break
            time.sleep(wait)
        else:
            print(f"Could not delete the temporary folder. You can delete it yourself: {folder}")


def benchmark(count, workers, folder):
    source, db = folder / "documents.jsonl", folder / "one.db"
    planted = make_documents(source, count)
    size = source.stat().st_size
    print(f"{count} invented documents, {size / 1e6:.0f} MB. Planted: {planted}\n")
    runs = {"first run": measure(source, db), "again, nothing changed": measure(source, db)}
    if workers > 1:
        runs[f"first run, {workers} processes"] = measure(source, folder / "many.db", workers)
    saved = stop_in_the_middle(source, folder / "stopped.db", count)
    runs["continued after a forced stop"] = measure(source, folder / "stopped.db")
    changed = make_documents(source, count, changed=0.01).get("changed", 0)
    runs["again, about 1% changed"] = measure(source, db)

    first, again, last = runs["first run"], runs["again, nothing changed"], runs["again, about 1% changed"]
    resumed, problems = runs["continued after a forced stop"], first["totals"]["problems"]
    found = {"duplicates": first["totals"]["duplicates"],
             **{name: sum(n for p, n in problems.items() if name in p) for name in ("not a valid line", "too short")}}
    checks = {
        "every planted duplicate and problem was found, and no others":
            all(found[k] == planted.get(k, 0) for k in found) and sum(problems.values()) == found["not a valid line"] + found["too short"],
        "nothing was processed again when nothing changed": again["unchanged"] == count,
        "only the changed documents were processed again": last["changed"] == changed and last["unchanged"] == count - changed,
        "every way of running gives the same database":
            len({r["fingerprint"] for name, r in runs.items() if name != "again, about 1% changed"}) == 1,
        "the stopped run kept its finished work": saved is not None and resumed["unchanged"] >= saved > 0,
    }
    return {"generated_documents": True, "documents": count, "input_mb": round(size / 1e6, 1), "planted": planted,
            "found": found, "changed": changed, "saved_before_stop": saved, "checks": checks, "runs": runs,
            "computer": {"system": platform.platform(), "processors": os.cpu_count(), "python": platform.python_version()}}


def describe(report):
    lines = [f"{'':<32}{'seconds':>9}{'documents/s':>13}{'memory':>10}{'processed':>11}"]
    for name, r in report["runs"].items():
        lines.append(f"{name:<32}{r['seconds']:>9}{r['documents_per_second']:>13}{r['peak_memory_mb'] or '?':>7} MB"
                     f"{r['new'] + r['changed']:>11}")
    lines.append("")
    lines += [f"{'ok    ' if ok else 'WRONG '} {name}" for name, ok in report["checks"].items()]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="for the run with several processes")
    args = parser.parse_args(argv)
    if args.documents < 2000:
        raise SystemExit("Use at least 2000 documents: a smaller run ends before it can be stopped.")
    with temporary_folder() as folder:  # needs about 5 times the input size on disk
        report = benchmark(args.documents, args.workers, folder)
    print(describe(report))
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"pipeline_benchmark_{datetime.now():%Y%m%d-%H%M%S}.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"\nSaved {path.name}")
    if not all(report["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
