"""Where does the time go, and how often does the assistant refuse or block? Reads the log: free, no key.

Run:  python -m evals.trace_report                       everything in logs/requests.jsonl
      python -m evals.trace_report --since 2027-01-05    only from this day on, for example one test session

It shows real use, not quality: nobody has checked whether these answers were right. It prints
numbers and step names, never what a student asked. "Usual" is the median: half were faster.
"""
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from lau_assistant import config

ORDER = ["search the rules", "write the answer", "check, code only", "check, code and model"]
STATUSES = ["answered", "clarify", "refused", "blocked", "error"]


def local_time(row):
    return datetime.fromisoformat(row["time"]).astimezone()


def read_log(path, since=None):
    """Return (rows, number of lines that could not be read)."""
    rows, broken = [], 0
    with Path(path).open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                day = local_time(row).date()
                row["status"], row["latency_s"] + row["waited_s"]
            except (ValueError, KeyError, TypeError):  # for example the computer was switched off while saving
                broken += 1
                continue
            if since is None or day >= since:
                rows.append(row)
    return rows, broken


def step_name(step):
    """The model is asked only when the checks in code pass, so a check without it stopped at the code."""
    used_model = step.get("calls", 0) + step.get("cached_calls", 0) > 0
    name = {"search": ORDER[0], "write": ORDER[1], "check": ORDER[3 if used_model else 2]}.get(step["step"], step["step"])
    return name + (" again" if step["attempt"] > 1 else "")


def position(key):
    attempt, name = key
    name = name.replace(" again", "")
    return attempt, ORDER.index(name) if name in ORDER else len(ORDER)


def share(part, whole):
    return f"{part}/{whole} ({100 * part / whole:.0f}%)"


def describe_steps(rows):
    """Only the time spent working. Waiting for the request limit is shown apart: it is not slowness."""
    steps = {}
    for row in rows:
        for step in row["steps"]:
            steps.setdefault((step["attempt"], step_name(step)), []).append(step)
    working = {key: [max(0.0, s["seconds"] - s.get("waited_s", 0)) for s in found] for key, found in steps.items()}
    total = sum(map(sum, working.values())) or 1
    lines = [f"{'Step':<28}{'times':>6}{'usual':>9}{'slowest':>10}{'of all time':>13}{'failed':>8}"]
    for key in sorted(steps, key=position):
        seconds = working[key]
        lines.append(f"{key[1]:<28}{len(seconds):>6}{median(seconds):>8.2f}s{max(seconds):>9.2f}s"
                     f"{100 * sum(seconds) / total:>12.0f}%{sum(not s['ok'] for s in steps[key]):>8}")
    return lines


def report(rows, broken=0, slowest=3):
    lines = []
    if broken:
        lines.append(f"{broken} lines could not be read and are left out.")
    if not rows:
        return "\n".join(lines + ["No questions in this period."])
    times = sorted(local_time(r) for r in rows)
    lines += [f"{len(rows)} questions, {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M}", "", "What happened"]
    counts = Counter(r["status"] for r in rows)
    lines += [f"  {s:<10}{share(counts[s], len(rows))}" for s in STATUSES if counts[s]]
    failed_checks = Counter(c for r in rows if r["status"] == "blocked" for c in r.get("failed_checks", []))
    if failed_checks:
        lines.append("  Blocked because of: " + ", ".join(f"{name} {n}" for name, n in failed_checks.most_common()))
    errors = Counter(r.get("error_type") for r in rows if r["status"] == "error")
    if errors:
        lines.append("  Errors: " + ", ".join(f"{name} {n}" for name, n in errors.most_common()))
    corrections = Counter(r["correction"]["outcome"] for r in rows if r.get("correction"))
    if corrections:
        lines.append("  Second chances: " + ", ".join(f"{name} {n}" for name, n in corrections.most_common()))

    seconds, waited = [r["latency_s"] for r in rows], [r["waited_s"] for r in rows]
    lines += ["", f"Time for one question: usual {median(seconds):.1f}s, slowest {max(seconds):.1f}s",
              f"  {sum(w > 0 for w in waited)} questions had to wait for the request limit or a retry, "
              f"{sum(waited):.1f}s in total",
              f"Requests to the model: {sum(r.get('calls', 0) for r in rows)}, {sum(r.get('retries', 0) for r in rows)} "
              f"of them repeated. Tokens for one question: usual "
              f"{median(r.get('input_tokens', 0) + r.get('output_tokens', 0) for r in rows):.0f}", ""]

    traced = [r for r in rows if r.get("steps")]
    if traced:
        lines += describe_steps(traced) + ["(without waiting)"]
    if len(traced) < len(rows):
        lines.append(f"{len(rows) - len(traced)} older questions have no steps.")
    if traced:
        lines += ["", "Slowest questions"]
        for row in sorted(traced, key=lambda r: -r["latency_s"])[:slowest]:
            parts = ", ".join(f"{step_name(s)} {s['seconds']:.1f}s" for s in row["steps"])
            wait = f", {row['waited_s']:.1f}s of it waiting" if row["waited_s"] else ""
            lines.append(f"  {local_time(row):%m-%d %H:%M} {row['status']}, {row['latency_s']:.1f}s{wait}: {parts}")
    if len(rows) < 30:
        lines += ["", f"Only {len(rows)} questions: read this as examples, not as statistics."]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=config.LOG_PATH)
    parser.add_argument("--since", type=lambda text: datetime.strptime(text, "%Y-%m-%d").date(), metavar="YYYY-MM-DD")
    args = parser.parse_args(argv)
    if not args.log.exists():
        raise SystemExit(f"There is no log yet at {args.log}. Ask the assistant a question first.")
    print(report(*read_log(args.log, args.since)))


if __name__ == "__main__":
    main()
